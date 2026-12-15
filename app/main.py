"""FastAPI application entrypoint for PolicyPulse."""

from __future__ import annotations

import json
import logging
import os
import re
import statistics
import unicodedata
import uuid
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
from pypdf import PdfReader

from app.agents.orchestrator import run_agent
from app.agents.schemas import AgentRequest, AgentResponse
from app.agents.tools import get_policy_index_store
from app.config import get_settings
from app.observability.tracer import read_recent_traces
from scripts.build_index import build_policy_index

logger = logging.getLogger(__name__)
MAX_UPLOAD_SIZE_BYTES = 10 * 1024 * 1024
MAX_FILENAME_STEM_LENGTH = 100
# The PDF header must appear within the first 1024 bytes (ISO 32000-1, 7.5.2).
_PDF_HEADER = b"%PDF-"
_PDF_HEADER_WINDOW = 1024
_UNSAFE_FILENAME_CHARS = re.compile(r"[^\w.\- ]+")


class UploadRejected(ValueError):
    """An uploaded file that cannot be accepted, with a message safe to show the user."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def sanitize_pdf_filename(raw_name: str) -> str:
    """Reduce a client-supplied name to a plain, visible ``<stem>.pdf`` file name.

    Drops any directory part (``/`` or ``\\``), replaces characters other than
    letters, digits, ``.``, ``-``, ``_`` and spaces, strips leading dots so the file
    is never hidden, and caps the length.
    """
    name = unicodedata.normalize("NFC", raw_name).replace("\\", "/").rsplit("/", 1)[-1].strip()
    stem, dot, extension = name.rpartition(".")
    if not dot or extension.lower() != "pdf":
        raise UploadRejected("Only PDF files are supported.")
    stem = _UNSAFE_FILENAME_CHARS.sub("_", stem)
    stem = re.sub(r"_{2,}", "_", stem).strip(" ._")[:MAX_FILENAME_STEM_LENGTH].strip(" ._")
    if not stem:
        raise UploadRejected("The file name must contain letters or numbers before .pdf.")
    return f"{stem}.pdf"


def validate_pdf_contents(contents: bytes) -> int:
    """Check that the bytes are a readable, unencrypted PDF with extractable text.

    Returns the page count. Raises ``UploadRejected`` with a user-facing reason.
    """
    if _PDF_HEADER not in contents[:_PDF_HEADER_WINDOW]:
        raise UploadRejected("The file is not a PDF (no PDF header found).")
    try:
        reader = PdfReader(BytesIO(contents))
        if reader.is_encrypted:
            raise UploadRejected("Password-protected PDFs are not supported.")
        page_count = len(reader.pages)
        if page_count == 0:
            raise UploadRejected("The PDF has no pages.")
        has_text = any((page.extract_text() or "").strip() for page in reader.pages)
    except UploadRejected:
        raise
    except Exception as error:
        raise UploadRejected("The PDF could not be read; it may be damaged.") from error
    if not has_text:
        raise UploadRejected(
            "The PDF has no extractable text (scanned documents need OCR before upload)."
        )
    return page_count


def _find_existing_policy(policies_dir: Path, file_name: str) -> Path | None:
    """Find a stored policy with the same name, ignoring case (as on macOS and Windows)."""
    wanted = file_name.lower()
    for candidate in policies_dir.glob("*.pdf"):
        if candidate.name.lower() == wanted:
            return candidate
    return None


class HealthResponse(BaseModel):
    status: str


class MetadataResponse(BaseModel):
    model_provider: str
    model_name: str
    embedding_model: str
    deployment_target: str
    index_ready: bool
    chunk_count: int = 0
    index_built_at: str | None = None
    vector_count: int = 0
    index_error: str | None = None
    latency_last_ms: int | None = None
    latency_p50_ms: int | None = None
    recent_trace_count: int = 0


class UploadResponse(BaseModel):
    filename: str
    chunk_count: int
    vector_count: int
    index_built_at: str | None = None
    message: str


def _compute_latency_stats() -> tuple[int | None, int | None, int]:
    traces = read_recent_traces(limit=20)
    if not traces:
        return None, None, 0

    latencies = [trace.latency_ms for trace in traces]
    last_latency = latencies[-1]
    p50_latency = int(statistics.median(latencies))
    return last_latency, p50_latency, len(traces)


def _read_index_metadata() -> dict[str, Any]:
    settings = get_settings()
    if not settings.chunks_path.exists():
        return {}

    try:
        payload = json.loads(settings.chunks_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}

    return payload if isinstance(payload, dict) else {}


def _build_metadata_response(
    *,
    index_ready: bool,
    index_error: str | None = None,
) -> MetadataResponse:
    settings = get_settings()
    index_metadata = _read_index_metadata() if index_ready else {}
    last_latency, p50_latency, trace_count = _compute_latency_stats()

    vector_count = 0
    if index_ready:
        store = get_policy_index_store()
        if store.is_loaded and store._index is not None:
            vector_count = int(store._index.ntotal)

    return MetadataResponse(
        model_provider=settings.model_provider,
        model_name=settings.resolved_model_name,
        embedding_model=settings.resolved_embedding_model_name,
        deployment_target=settings.deployment_target,
        index_ready=index_ready,
        chunk_count=int(index_metadata.get("chunk_count", 0)),
        index_built_at=str(index_metadata["built_at"]) if index_metadata.get("built_at") else None,
        vector_count=vector_count,
        index_error=index_error,
        latency_last_ms=last_latency,
        latency_p50_ms=p50_latency,
        recent_trace_count=trace_count,
    )


def _sync_index_app_state(app: FastAPI) -> None:
    """Mirror warmed indexes from the policy store onto FastAPI app state."""
    store = get_policy_index_store()
    app.state.policy_index_store = store
    app.state.bm25_index = store.bm25_index


def _reload_index_state(app: FastAPI) -> dict[str, Any]:
    """Rebuild in-memory hybrid indexes from disk and sync FastAPI app flags."""
    store = get_policy_index_store()
    store.reload()
    app.state.index_ready = True
    app.state.index_error = None
    _sync_index_app_state(app)

    index_metadata = _read_index_metadata()
    vector_count = int(store._index.ntotal) if store._index is not None else 0
    return {
        "chunk_count": int(index_metadata.get("chunk_count", vector_count)),
        "vector_count": vector_count,
        "index_built_at": index_metadata.get("built_at"),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm-load the FAISS and BM25 indexes on startup for fast first retrieval."""
    index_ready = False
    index_error: str | None = None

    try:
        store = get_policy_index_store()
        store.load()
        index_ready = True
        _sync_index_app_state(app)
        logger.info(
            "Policy indexes loaded (%s vectors, bm25=%s).",
            store._index.ntotal if store._index is not None else 0,
            "ready" if store.bm25_index is not None else "missing",
        )
    except FileNotFoundError as error:
        index_error = str(error)
        logger.warning("Policy index not loaded at startup: %s", error)
    except Exception as error:
        index_error = str(error)
        logger.exception("Unexpected error while loading policy index: %s", error)

    app.state.index_ready = index_ready
    app.state.index_error = index_error
    if not index_ready:
        app.state.policy_index_store = None
        app.state.bm25_index = None
    yield


app = FastAPI(
    title="PolicyPulse",
    description="Enterprise Policy Copilot API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness probe for orchestrators and Cloud Run."""
    return HealthResponse(status="ok")


@app.get("/metadata", response_model=MetadataResponse)
def metadata() -> MetadataResponse:
    """Expose deployment, model, index, and latency telemetry for the UI sidebar."""
    index_ready = bool(getattr(app.state, "index_ready", False))
    index_error = getattr(app.state, "index_error", None)
    return _build_metadata_response(index_ready=index_ready, index_error=index_error)


@app.post("/agent", response_model=AgentResponse)
def agent(request: AgentRequest) -> AgentResponse:
    """Run the policy agent orchestrator for a user query."""
    if not getattr(app.state, "index_ready", False):
        raise HTTPException(
            status_code=503,
            detail=(
                "Policy index is not loaded. "
                "Add PDFs to data/policies/ and run `python scripts/build_index.py`."
            ),
        )

    return run_agent(request)


@app.post("/upload", response_model=UploadResponse)
async def upload_policy(file: UploadFile = File(...)) -> UploadResponse:
    """Validate an uploaded PDF, store it, rebuild the index, and hot-reload it.

    - The file must be a readable, unencrypted PDF with extractable text; the name is
      reduced to a safe ``<stem>.pdf``.
    - A different document with the same name is refused (409) instead of silently
      replacing the stored policy. Re-uploading identical bytes is accepted.
    - Rejected files never reach the policies directory. If the rebuild fails, a newly
      added file is removed again and the previous index is reloaded when possible.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")

    settings = get_settings()
    try:
        safe_name = sanitize_pdf_filename(file.filename)
        # Read at most one byte past the limit so oversized uploads are not held in memory.
        contents = await file.read(MAX_UPLOAD_SIZE_BYTES + 1)
        if not contents:
            raise UploadRejected("Uploaded file is empty.")
        if len(contents) > MAX_UPLOAD_SIZE_BYTES:
            max_mb = MAX_UPLOAD_SIZE_BYTES // (1024 * 1024)
            raise UploadRejected(f"File exceeds maximum allowed size of {max_mb}MB.", 413)
        validate_pdf_contents(contents)

        settings.policies_dir.mkdir(parents=True, exist_ok=True)
        existing = _find_existing_policy(settings.policies_dir, safe_name)
        if existing is not None and existing.read_bytes() != contents:
            raise UploadRejected(
                f"A different policy named '{existing.name}' already exists. "
                "Rename the file to add it as a new policy.",
                409,
            )
    except UploadRejected as rejection:
        raise HTTPException(status_code=rejection.status_code, detail=str(rejection)) from None

    added_path: Path | None = None
    if existing is not None:
        safe_name = existing.name  # identical re-upload: keep the stored name
    else:
        destination = settings.policies_dir / safe_name
        # Write to a temporary name that the index build ignores, then move it into place.
        partial = settings.policies_dir / f".upload-{uuid.uuid4().hex}.part"
        try:
            partial.write_bytes(contents)
            os.replace(partial, destination)
        finally:
            partial.unlink(missing_ok=True)
        added_path = destination

    try:
        build_summary = build_policy_index()
        index_state = _reload_index_state(app)
    except Exception as error:
        logger.exception("Policy upload and index rebuild failed: %s", error)
        if added_path is not None:
            added_path.unlink(missing_ok=True)
        _restore_previous_index(app, error)
        raise HTTPException(
            status_code=500,
            detail=f"Index rebuild failed, so '{safe_name}' was not added: {error}",
        ) from error

    chunk_count = int(build_summary.get("chunk_count", index_state["chunk_count"]))
    vector_count = int(index_state["vector_count"])
    built_at = index_state.get("index_built_at")
    action = "Saved" if added_path is not None else "Already stored"

    return UploadResponse(
        filename=safe_name,
        chunk_count=chunk_count,
        vector_count=vector_count,
        index_built_at=str(built_at) if built_at else None,
        message=f"{action} '{safe_name}' and rebuilt the policy index.",
    )


def _restore_previous_index(app: FastAPI, build_error: Exception) -> None:
    """After a failed rebuild, keep serving the index still on disk if it loads."""
    try:
        _reload_index_state(app)
    except Exception as reload_error:
        app.state.index_ready = False
        app.state.index_error = f"Index rebuild failed ({build_error}); reload failed ({reload_error})"
