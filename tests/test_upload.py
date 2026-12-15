"""Regression tests for POST /upload validation, naming, collisions and cleanup (PP-014)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from app.main import MAX_UPLOAD_SIZE_BYTES, UploadRejected, app, sanitize_pdf_filename
from scripts.build_index import collect_policy_chunks
from tests.pdf_fixtures import make_encrypted_pdf, make_pdf

EXISTING_NAME = "handbook.pdf"
EXISTING_PDF = make_pdf("Original handbook: remote work two days a week.")


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    index_store = MagicMock()
    index_store.is_loaded = True
    index_store._index = MagicMock(ntotal=3)
    index_store._metadata = {}
    monkeypatch.setattr("app.main.get_policy_index_store", lambda: index_store)
    return index_store


@pytest.fixture
def policies_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "policies"
    directory.mkdir()
    (directory / EXISTING_NAME).write_bytes(EXISTING_PDF)
    monkeypatch.setenv("POLICIES_DIR", str(directory))
    monkeypatch.setenv("CHUNKS_PATH", str(tmp_path / "chunks.json"))
    monkeypatch.setenv("LOG_PATH", str(tmp_path / "structured_logs.jsonl"))
    from app.config import get_settings

    get_settings.cache_clear()
    yield directory
    get_settings.cache_clear()


@pytest.fixture
def build_calls(monkeypatch: pytest.MonkeyPatch, policies_dir: Path) -> list[list[str]]:
    """Replace the index build with real PDF parsing and no embedding API calls."""
    calls: list[list[str]] = []

    def fake_build() -> dict[str, int]:
        calls.append(sorted(path.name for path in policies_dir.glob("*.pdf")))
        return {"chunk_count": len(collect_policy_chunks(policies_dir))}

    monkeypatch.setattr("app.main.build_policy_index", fake_build)
    return calls


@pytest.fixture
def client(store: MagicMock, policies_dir: Path, build_calls) -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


def _upload(client: TestClient, name: str, content: bytes):
    return client.post("/upload", files={"file": (name, content, "application/pdf")})


def _stored(policies_dir: Path) -> list[str]:
    # Includes hidden files, so a leftover temporary file would show up here.
    return sorted(path.name for path in policies_dir.iterdir())


# --- content validation ------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (b"MZ\x90\x00 not a pdf at all", "not a PDF"),
        (b"%PDF-1.7\n truncated", "could not be read"),
        (make_encrypted_pdf(), "Password-protected"),
        (make_pdf(""), "no extractable text"),
    ],
    ids=["no-header", "damaged", "encrypted", "no-text"],
)
def test_invalid_pdf_content_is_rejected_and_not_stored(
    client: TestClient, policies_dir: Path, build_calls, store, content: bytes, reason: str
) -> None:
    response = _upload(client, "policy.pdf", content)

    assert response.status_code == 400
    assert reason in response.json()["detail"]
    assert _stored(policies_dir) == [EXISTING_NAME]
    assert build_calls == []
    assert app.state.index_ready is True


def test_rejected_upload_does_not_break_later_uploads(
    client: TestClient, policies_dir: Path, build_calls
) -> None:
    assert _upload(client, "junk.pdf", b"this is not a pdf").status_code == 400

    response = _upload(client, "leave.pdf", make_pdf("Leave policy: 25 days."))

    assert response.status_code == 200, response.json()
    assert build_calls == [[EXISTING_NAME, "leave.pdf"]]
    assert response.json()["chunk_count"] == 2


def test_oversized_upload_is_rejected_without_storing(
    client: TestClient, policies_dir: Path, build_calls
) -> None:
    content = b"%PDF-1.4\n" + b"0" * MAX_UPLOAD_SIZE_BYTES

    response = _upload(client, "big.pdf", content)

    assert response.status_code == 413
    assert "maximum allowed size" in response.json()["detail"]
    assert _stored(policies_dir) == [EXISTING_NAME]
    assert build_calls == []


def test_empty_upload_is_rejected(client: TestClient, policies_dir: Path) -> None:
    response = _upload(client, "empty.pdf", b"")
    assert response.status_code == 400
    assert _stored(policies_dir) == [EXISTING_NAME]


# --- file names ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("policy.pdf", "policy.pdf"),
        ("Policy.PDF", "Policy.pdf"),
        ("../../etc/passwd.pdf", "passwd.pdf"),
        ("..\\..\\windows\\leave.pdf", "leave.pdf"),
        ("my policy (v2).pdf", "my policy _v2.pdf"),
        ("a\x00b\nc.pdf", "a_b_c.pdf"),
        ("política de viajes.pdf", "política de viajes.pdf"),
        ("..hidden.pdf", "hidden.pdf"),
        ("x" * 300 + ".pdf", "x" * 100 + ".pdf"),
    ],
)
def test_sanitize_pdf_filename(raw: str, expected: str) -> None:
    assert sanitize_pdf_filename(raw) == expected


@pytest.mark.parametrize("raw", [".pdf", "...pdf", "__.pdf", "notes.txt", "report.pdf.exe", "pdf"])
def test_sanitize_pdf_filename_rejects_unusable_names(raw: str) -> None:
    with pytest.raises(UploadRejected):
        sanitize_pdf_filename(raw)


def test_unsafe_name_is_stored_under_its_sanitized_name(
    client: TestClient, policies_dir: Path
) -> None:
    response = _upload(client, "../../travel (2026).pdf", make_pdf("Travel policy."))

    assert response.status_code == 200
    assert response.json()["filename"] == "travel _2026.pdf"
    assert _stored(policies_dir) == [EXISTING_NAME, "travel _2026.pdf"]


# --- collisions ------------------------------------------------------------------


@pytest.mark.parametrize("name", [EXISTING_NAME, "HANDBOOK.pdf"])
def test_different_document_with_existing_name_is_refused(
    client: TestClient, policies_dir: Path, build_calls, name: str
) -> None:
    response = _upload(client, name, make_pdf("Replacement handbook."))

    assert response.status_code == 409
    assert "already exists" in response.json()["detail"]
    assert (policies_dir / EXISTING_NAME).read_bytes() == EXISTING_PDF
    assert _stored(policies_dir) == [EXISTING_NAME]
    assert build_calls == []


def test_identical_reupload_is_accepted_without_duplicating(
    client: TestClient, policies_dir: Path, build_calls
) -> None:
    response = _upload(client, EXISTING_NAME, EXISTING_PDF)

    assert response.status_code == 200
    assert response.json()["message"].startswith("Already stored")
    assert _stored(policies_dir) == [EXISTING_NAME]
    assert build_calls == [[EXISTING_NAME]]


# --- failed rebuilds -----------------------------------------------------------


def test_failed_rebuild_removes_new_file_and_keeps_previous_index(
    client: TestClient, policies_dir: Path, store: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_build() -> dict[str, int]:
        raise RuntimeError("embedding API unavailable")

    monkeypatch.setattr("app.main.build_policy_index", failing_build)
    store.reload.reset_mock()

    response = _upload(client, "new.pdf", make_pdf("New policy."))

    assert response.status_code == 500
    assert "was not added" in response.json()["detail"]
    assert _stored(policies_dir) == [EXISTING_NAME]
    store.reload.assert_called_once()  # previous index reloaded from disk
    assert app.state.index_ready is True


def test_failed_rebuild_and_failed_reload_mark_index_unavailable(
    client: TestClient, policies_dir: Path, store: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "app.main.build_policy_index", MagicMock(side_effect=RuntimeError("build broke"))
    )
    store.reload.side_effect = RuntimeError("index files missing")

    response = _upload(client, "new.pdf", make_pdf("New policy."))

    assert response.status_code == 500
    assert _stored(policies_dir) == [EXISTING_NAME]
    assert app.state.index_ready is False
    assert "build broke" in app.state.index_error
    assert "index files missing" in app.state.index_error


def test_failed_identical_reupload_keeps_the_stored_file(
    client: TestClient, policies_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "app.main.build_policy_index", MagicMock(side_effect=RuntimeError("build broke"))
    )

    response = _upload(client, EXISTING_NAME, EXISTING_PDF)

    assert response.status_code == 500
    assert _stored(policies_dir) == [EXISTING_NAME]
