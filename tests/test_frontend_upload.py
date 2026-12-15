"""The frontend sends each file selection to /upload once, even when the upload fails."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from tests.pdf_fixtures import make_pdf

APP_PATH = str(Path(__file__).resolve().parents[1] / "frontend" / "streamlit_app.py")
CONFLICT_DETAIL = "A different policy named 'handbook.pdf' already exists."


class _FakeBackend(BaseHTTPRequestHandler):
    upload_posts = 0

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        self._send_json(200, {"deployment_target": "local", "index_ready": True})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        self.rfile.read(length)
        type(self).upload_posts += 1
        self._send_json(409, {"detail": CONFLICT_DETAIL})

    def log_message(self, *args) -> None:
        pass


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch):
    _FakeBackend.upload_posts = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeBackend)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    for name in ("DEMO_AUTH_DISABLED", "K_SERVICE", "DEPLOYMENT_TARGET"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("DEMO_PASSWORD", "s3cret-value")
    monkeypatch.setenv("BACKEND_URL", f"http://127.0.0.1:{server.server_port}")
    yield _FakeBackend
    server.shutdown()


def _upload_errors(at: AppTest) -> list[str]:
    return [error.value for error in at.sidebar.error if CONFLICT_DETAIL in error.value]


def test_failed_upload_is_not_resent_on_every_rerun(backend) -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    at.text_input[0].input("s3cret-value").run()
    assert at.chat_input

    at.file_uploader[0].upload("handbook.pdf", make_pdf("New handbook."), "application/pdf").run()
    assert backend.upload_posts == 1
    assert _upload_errors(at), "the backend's reason should be shown"

    at.run()  # any later interaction reruns the script
    at.run()
    assert backend.upload_posts == 1
    assert _upload_errors(at), "the error stays visible while the file is selected"

    # Removing the file and adding it again is a new attempt.
    at.file_uploader[0].clear().run()
    assert not _upload_errors(at)
    at.file_uploader[0].upload("handbook.pdf", make_pdf("New handbook."), "application/pdf").run()
    assert backend.upload_posts == 2
