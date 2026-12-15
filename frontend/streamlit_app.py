"""PolicyPulse Streamlit frontend — chat UI with telemetry sidebar and XAI inspector."""

from __future__ import annotations

import hmac
import os
import time
from typing import Any, Mapping

import httpx
import streamlit as st

DEFAULT_BACKEND_URL = "http://127.0.0.1:8000"
REQUEST_TIMEOUT_SECONDS = 120.0
METADATA_TIMEOUT_SECONDS = 5.0
UPLOAD_TIMEOUT_SECONDS = 300.0
# Explicit local-only opt-out for the demo password gate. Ignored on Cloud Run.
DEMO_AUTH_DISABLED_ENV = "DEMO_AUTH_DISABLED"
_TRUTHY_VALUES = {"1", "true", "yes", "on"}
_IDENTITY_TOKEN_TTL_SECONDS = 50 * 60
_identity_token_cache: dict[str, float | str] = {"token": "", "expires_at": 0.0}


def get_backend_url() -> str:
    return os.getenv("BACKEND_URL", DEFAULT_BACKEND_URL).rstrip("/")


def is_cloud_run_deployment(env: Mapping[str, str] | None = None) -> bool:
    """True only on Cloud Run; local and Docker Compose skip IAM token fetch."""
    env = os.environ if env is None else env
    if env.get("K_SERVICE"):
        return True
    deployment_target = (env.get("DEPLOYMENT_TARGET") or "").strip().lower().replace("_", "-")
    return deployment_target == "cloud-run"


def _fetch_identity_token(audience: str) -> str:
    """Lazy-import google-auth so local/Docker images never require it at import time."""
    import google.auth.transport.requests
    import google.oauth2.id_token

    auth_request = google.auth.transport.requests.Request()
    return google.oauth2.id_token.fetch_id_token(auth_request, audience)


def _get_cached_identity_token(audience: str) -> str:
    """Return a cached Cloud Run identity token, refreshing before ~1-hour expiry."""
    now = time.time()
    cached_token = str(_identity_token_cache.get("token", ""))
    expires_at = float(_identity_token_cache.get("expires_at", 0.0))
    if cached_token and now < expires_at:
        return cached_token

    token = _fetch_identity_token(audience)
    _identity_token_cache["token"] = token
    _identity_token_cache["expires_at"] = now + _IDENTITY_TOKEN_TTL_SECONDS
    return token


def get_backend_auth_headers(backend_url: str) -> dict[str, str]:
    """Attach IAM identity token on Cloud Run; no auth headers for local/Docker."""
    if not is_cloud_run_deployment():
        return {}

    audience = backend_url.rstrip("/")
    token = _get_cached_identity_token(audience)
    return {"Authorization": f"Bearer {token}"}


class DemoAuthConfigError(RuntimeError):
    """Raised when the demo password gate is not configured safely."""


def resolve_demo_auth(env: Mapping[str, str] | None = None) -> str | None:
    """Return the configured demo password, or None when auth is explicitly disabled.

    Security boundary:
    - A non-empty ``DEMO_PASSWORD`` (surrounding whitespace ignored) enables the gate.
    - There is no built-in fallback password. An unset or blank ``DEMO_PASSWORD``
      fails closed with ``DemoAuthConfigError``.
    - Local development may opt out explicitly with ``DEMO_AUTH_DISABLED=true``.
      The opt-out is refused on Cloud Run, where the frontend is publicly reachable.
    """
    env = os.environ if env is None else env

    password = (env.get("DEMO_PASSWORD") or "").strip()
    if password:
        return password

    auth_disabled = (env.get(DEMO_AUTH_DISABLED_ENV) or "").strip().lower() in _TRUTHY_VALUES
    if auth_disabled and not is_cloud_run_deployment(env):
        return None

    if auth_disabled:
        raise DemoAuthConfigError(
            f"{DEMO_AUTH_DISABLED_ENV} is not allowed on Cloud Run. "
            "Set DEMO_PASSWORD (for example from Secret Manager)."
        )
    raise DemoAuthConfigError(
        "DEMO_PASSWORD is not set. Set it to a non-empty value, or for local "
        f"development only set {DEMO_AUTH_DISABLED_ENV}=true to run without the password gate."
    )


def is_password_correct(candidate: str, expected: str) -> bool:
    """Compare passwords in constant time; an empty candidate never matches."""
    if not candidate or not expected:
        return False
    return hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "last_upload_key" not in st.session_state:
        st.session_state.last_upload_key = None
    if "password_correct" not in st.session_state:
        st.session_state.password_correct = False


def score_to_match_percent(score: float) -> int:
    """Convert a cosine-style retrieval score into a 0-100 match percentage."""
    normalized = max(0.0, min(float(score), 1.0))
    return int(round(normalized * 100))


def score_to_progress_value(score: float) -> float:
    """Normalize retrieval score for Streamlit progress widgets."""
    return max(0.0, min(float(score), 1.0))


def escape_markdown_dollars(text: str) -> str:
    """Prevent Streamlit from treating paired $ as LaTeX math delimiters."""
    return text.replace("$", "\\$")


def fetch_metadata(backend_url: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        headers = get_backend_auth_headers(backend_url)
        with httpx.Client(timeout=METADATA_TIMEOUT_SECONDS) as client:
            response = client.get(f"{backend_url}/metadata", headers=headers)
            response.raise_for_status()
            return response.json(), None
    except httpx.ConnectError:
        return None, "Backend server is unreachable. Start FastAPI with `uvicorn app.main:app --port 8000`."
    except httpx.TimeoutException:
        return None, "Metadata request timed out."
    except httpx.HTTPStatusError as error:
        return None, f"Metadata request failed ({error.response.status_code})."
    except Exception as error:
        return None, f"Unexpected metadata error: {error}"


def upload_policy_pdf(
    backend_url: str,
    uploaded_file: Any,
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        headers = get_backend_auth_headers(backend_url)
        with httpx.Client(timeout=UPLOAD_TIMEOUT_SECONDS) as client:
            response = client.post(
                f"{backend_url}/upload",
                headers=headers,
                files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
            )
            response.raise_for_status()
            return response.json(), None
    except httpx.ConnectError:
        return None, "Backend server is unreachable. Ensure FastAPI is running on port 8000."
    except httpx.TimeoutException:
        return None, "Upload and indexing timed out. Try again with a smaller PDF."
    except httpx.HTTPStatusError as error:
        detail = error.response.text
        try:
            detail = error.response.json().get("detail", detail)
        except Exception:
            pass
        return None, f"Upload failed ({error.response.status_code}): {detail}"
    except Exception as error:
        return None, f"Unexpected upload error: {error}"


def query_agent(backend_url: str, query: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        headers = get_backend_auth_headers(backend_url)
        with httpx.Client(timeout=REQUEST_TIMEOUT_SECONDS) as client:
            response = client.post(
                f"{backend_url}/agent",
                headers=headers,
                json={"query": query},
            )
            response.raise_for_status()
            return response.json(), None
    except httpx.ConnectError:
        return None, "Backend server is unreachable. Ensure FastAPI is running on port 8000."
    except httpx.TimeoutException:
        return None, "Agent request timed out. Try a shorter question or retry."
    except httpx.HTTPStatusError as error:
        detail = error.response.text
        try:
            detail = error.response.json().get("detail", detail)
        except Exception:
            pass
        return None, f"Agent request failed ({error.response.status_code}): {detail}"
    except Exception as error:
        return None, f"Unexpected agent error: {error}"


def render_policy_uploader(backend_url: str) -> None:
    st.sidebar.subheader("Upload Policy")
    st.sidebar.caption("Add a PDF to rebuild the local FAISS index instantly (max 10MB).")

    uploaded_file = st.sidebar.file_uploader(
        "Upload a policy PDF (Max 10MB)",
        type=["pdf"],
        accept_multiple_files=False,
        help="Backend enforces a strict 10MB file size limit.",
    )

    if uploaded_file is None:
        return

    upload_key = f"{uploaded_file.name}:{uploaded_file.size}"
    if st.session_state.last_upload_key == upload_key:
        return

    with st.sidebar.spinner("Processing and Indexing..."):
        payload, error = upload_policy_pdf(backend_url, uploaded_file)

    if error:
        st.sidebar.error(error)
        return

    assert payload is not None
    st.session_state.last_upload_key = upload_key
    st.sidebar.success(
        f"Indexed `{payload.get('filename')}` — "
        f"{payload.get('chunk_count', 0)} chunks, "
        f"{payload.get('vector_count', 0)} vectors."
    )
    st.rerun()


def render_sidebar(backend_url: str) -> dict[str, Any] | None:
    st.sidebar.title("System Telemetry")
    st.sidebar.caption("Live deployment and runtime metrics")

    render_policy_uploader(backend_url)
    st.sidebar.divider()

    metadata, error = fetch_metadata(backend_url)

    if error:
        st.sidebar.error(error)
        st.sidebar.metric("Backend", "Offline")
        return None

    assert metadata is not None
    st.sidebar.success("Backend connected")
    st.sidebar.metric("Deployment", metadata.get("deployment_target", "unknown").upper())

    st.sidebar.divider()
    st.sidebar.subheader("Model")
    st.sidebar.write(f"**Provider:** `{metadata.get('model_provider', 'n/a')}`")
    st.sidebar.write(f"**Chat model:** `{metadata.get('model_name', 'n/a')}`")
    st.sidebar.write(f"**Embedding model:** `{metadata.get('embedding_model', 'n/a')}`")

    st.sidebar.divider()
    st.sidebar.subheader("Policy Index")
    index_ready = bool(metadata.get("index_ready"))
    st.sidebar.metric("Index status", "Ready" if index_ready else "Not loaded")
    st.sidebar.metric("Chunks", metadata.get("chunk_count", 0))
    st.sidebar.metric("Vectors", metadata.get("vector_count", 0))

    built_at = metadata.get("index_built_at")
    if built_at:
        st.sidebar.caption(f"Last built: {built_at}")

    index_error = metadata.get("index_error")
    if index_error:
        st.sidebar.warning(index_error)

    st.sidebar.divider()
    st.sidebar.subheader("Latency")
    last_latency = metadata.get("latency_last_ms")
    p50_latency = metadata.get("latency_p50_ms")
    trace_count = metadata.get("recent_trace_count", 0)

    st.sidebar.metric("Last request", f"{last_latency} ms" if last_latency is not None else "—")
    st.sidebar.metric("p50 (recent)", f"{p50_latency} ms" if p50_latency is not None else "—")
    st.sidebar.caption(f"Based on {trace_count} recent trace(s)")

    st.sidebar.divider()
    st.sidebar.caption(f"API: `{backend_url}`")

    if st.sidebar.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    return metadata


def render_xai_inspector(trace: dict[str, Any]) -> None:
    with st.expander("XAI Inspector", expanded=False):
        cols = st.columns(3)
        cols[0].metric("Trace ID", trace.get("trace_id", "n/a")[:8] + "…")
        cols[1].metric("Latency", f"{trace.get('latency_ms', 0)} ms")
        cols[2].metric("Tool calls", len(trace.get("tool_calls", [])))

        raw_intent = trace.get("raw_intent")
        if raw_intent:
            st.markdown("**Raw intent**")
            st.info(escape_markdown_dollars(str(raw_intent)))

        tool_calls = trace.get("tool_calls", [])
        if tool_calls:
            st.markdown("**Selected tools**")
            for index, tool_call in enumerate(tool_calls, start=1):
                st.code(
                    f"{index}. {tool_call.get('name')} "
                    f"(latency: {tool_call.get('latency_ms', 0)} ms)\n"
                    f"args: {tool_call.get('args', {})}",
                    language="json",
                )

        chunks = trace.get("retrieved_chunks", [])
        st.markdown(f"**Retrieved chunks ({len(chunks)})**")
        st.caption(
            "Relative Match % is scaled to the top fused result for this query, "
            "not an absolute relevance score."
        )
        if not chunks:
            st.caption("No FAISS passages were retrieved for this response.")
            return

        for index, chunk in enumerate(chunks, start=1):
            source = chunk.get("source", "unknown")
            page = chunk.get("page", "n/a")
            score = float(chunk.get("score", 0.0))
            match_percent = score_to_match_percent(score)
            text = chunk.get("text", "")
            preview = text if len(text) <= 500 else text[:500] + "…"

            st.markdown(
                f"**Passage {index}** — `{source}` · page {page} · **{match_percent}% Relative Match**"
            )
            st.progress(
                score_to_progress_value(score),
                text=f"Relative match: {match_percent}%",
            )
            st.text(preview)
            if index < len(chunks):
                st.divider()


def render_chat_history() -> None:
    for message in st.session_state.messages:
        role = message["role"]
        with st.chat_message(role):
            content = message["content"]
            if role == "assistant":
                content = escape_markdown_dollars(content)
            st.markdown(content)
            if role == "assistant" and message.get("trace"):
                render_xai_inspector(message["trace"])


def handle_user_input(backend_url: str, prompt: str) -> None:
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching policies and synthesizing answer…"):
            payload, error = query_agent(backend_url, prompt)

        if error:
            st.error(error)
            st.session_state.messages.append(
                {"role": "assistant", "content": f"**Error:** {error}", "trace": None}
            )
            return

        assert payload is not None
        answer = payload.get("answer", "").strip() or "_No answer returned by the agent._"
        trace = payload.get("trace")

        st.markdown(escape_markdown_dollars(answer))
        if trace:
            render_xai_inspector(trace)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "trace": trace}
        )


def render_password_gateway() -> bool:
    """Render a password gate for public demo protection. Fails closed when misconfigured."""
    if st.session_state.password_correct:
        return True

    try:
        expected_password = resolve_demo_auth()
    except DemoAuthConfigError as error:
        st.title("PolicyPulse Demo Access")
        st.error(f"Demo access is not configured: {error}")
        return False

    if expected_password is None:
        # Explicit local-development opt-out (never honoured on Cloud Run).
        return True

    st.title("PolicyPulse Demo Access")
    st.caption(
        "PolicyPulse Demo — Password protected to prevent unauthorized LLM token consumption."
    )
    password = st.text_input("Enter demo password", type="password")

    if is_password_correct(password, expected_password):
        st.session_state.password_correct = True
        st.rerun()
    elif password:
        st.error("Incorrect password. Please try again.")

    return False


def main() -> None:
    st.set_page_config(
        page_title="PolicyPulse",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    init_session_state()
    backend_url = get_backend_url()

    if not render_password_gateway():
        return

    st.title("PolicyPulse")
    st.caption("Enterprise Policy Copilot — grounded answers from your indexed policy documents")

    render_sidebar(backend_url)

    render_chat_history()

    prompt = st.chat_input("Ask a question about company policies…")
    if prompt:
        handle_user_input(backend_url, prompt.strip())


if __name__ == "__main__":
    main()
