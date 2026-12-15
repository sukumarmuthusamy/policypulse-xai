"""Regression tests for the Streamlit demo password gate (fail-closed behaviour)."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit import config as streamlit_config
from streamlit.testing.v1 import AppTest

from frontend.streamlit_app import (
    DemoAuthConfigError,
    is_loopback_address,
    is_password_correct,
    resolve_demo_auth,
)

APP_PATH = str(Path(__file__).resolve().parents[1] / "frontend" / "streamlit_app.py")
GATE_TITLE = "PolicyPulse Demo Access"
APP_TITLE = "PolicyPulse"
# The fallback password the frontend used to accept when DEMO_PASSWORD was unset. It is
# public (README and git history), so it is also refused when configured explicitly.
FORMER_FALLBACK_PASSWORD = "suku-pulse"
LOOPBACK = "127.0.0.1"


# --- resolve_demo_auth -------------------------------------------------------


@pytest.mark.parametrize("env", [{}, {"DEMO_PASSWORD": ""}, {"DEMO_PASSWORD": "   \n"}])
def test_missing_or_blank_password_fails_closed(env: dict[str, str]) -> None:
    with pytest.raises(DemoAuthConfigError, match="DEMO_PASSWORD is not set"):
        resolve_demo_auth(env)


def test_configured_password_is_returned_without_surrounding_whitespace() -> None:
    # Secret Manager values created with `echo` carry a trailing newline.
    assert resolve_demo_auth({"DEMO_PASSWORD": "s3cret-value\n"}) == "s3cret-value"


@pytest.mark.parametrize("flag", ["true", "1", "YES", "on"])
def test_explicit_local_opt_out_disables_gate_on_loopback(flag: str) -> None:
    assert resolve_demo_auth({"DEMO_AUTH_DISABLED": flag}, server_address=LOOPBACK) is None


@pytest.mark.parametrize("flag", ["false", "0", "", "no"])
def test_non_truthy_opt_out_values_do_not_disable_gate(flag: str) -> None:
    with pytest.raises(DemoAuthConfigError):
        resolve_demo_auth({"DEMO_AUTH_DISABLED": flag}, server_address=LOOPBACK)


@pytest.mark.parametrize("address", [None, "", "0.0.0.0", "::", "192.168.1.20", "policypulse"])
def test_opt_out_is_refused_when_server_is_not_loopback_only(address: str | None) -> None:
    # Streamlit's default (no address) listens on every interface, as Docker does.
    with pytest.raises(DemoAuthConfigError, match="only allowed when Streamlit listens"):
        resolve_demo_auth({"DEMO_AUTH_DISABLED": "true"}, server_address=address)


@pytest.mark.parametrize("address", ["127.0.0.1", "127.0.0.2", "localhost", "::1", "[::1]"])
def test_loopback_addresses_are_recognised(address: str) -> None:
    assert is_loopback_address(address)


@pytest.mark.parametrize(
    "cloud_env",
    [{"K_SERVICE": "policypulse-frontend"}, {"DEPLOYMENT_TARGET": "cloud_run"}],
)
def test_opt_out_is_refused_on_cloud_run(cloud_env: dict[str, str]) -> None:
    env = {"DEMO_AUTH_DISABLED": "true", **cloud_env}
    with pytest.raises(DemoAuthConfigError, match="not allowed on Cloud Run"):
        resolve_demo_auth(env, server_address=LOOPBACK)


def test_configured_password_wins_over_opt_out() -> None:
    env = {"DEMO_PASSWORD": "s3cret-value", "DEMO_AUTH_DISABLED": "true"}
    assert resolve_demo_auth(env, server_address="0.0.0.0") == "s3cret-value"


@pytest.mark.parametrize("value", [FORMER_FALLBACK_PASSWORD, f"  {FORMER_FALLBACK_PASSWORD}\n"])
def test_explicitly_configured_published_password_is_refused(value: str) -> None:
    with pytest.raises(DemoAuthConfigError, match="published in this repository"):
        resolve_demo_auth({"DEMO_PASSWORD": value})


def test_similar_but_different_password_is_accepted() -> None:
    assert resolve_demo_auth({"DEMO_PASSWORD": "suku-pulse-2"}) == "suku-pulse-2"


# --- is_password_correct -----------------------------------------------------


def test_password_comparison() -> None:
    assert is_password_correct("s3cret-value", "s3cret-value")
    assert not is_password_correct("s3cret-valuE", "s3cret-value")
    assert not is_password_correct("", "s3cret-value")
    assert not is_password_correct("", "")


# --- Rendered app behaviour --------------------------------------------------


@pytest.fixture
def app_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in ("DEMO_PASSWORD", "DEMO_AUTH_DISABLED", "K_SERVICE", "DEPLOYMENT_TARGET"):
        monkeypatch.delenv(name, raising=False)
    # Unroutable backend: the app must not depend on a live backend to render the gate.
    monkeypatch.setenv("BACKEND_URL", "http://127.0.0.1:9")
    return monkeypatch


@pytest.fixture
def server_address():
    """Set Streamlit's server.address for a rendered-app test, then restore it."""
    previous = streamlit_config.get_option("server.address")

    def _set(address: str | None) -> None:
        streamlit_config.set_option("server.address", address)

    yield _set
    streamlit_config.set_option("server.address", previous)


def _run_app() -> AppTest:
    return AppTest.from_file(APP_PATH, default_timeout=30).run()


def _titles(at: AppTest) -> list[str]:
    return [title.value for title in at.title]


@pytest.mark.parametrize("password_value", [None, ""])
def test_app_refuses_access_when_password_not_configured(
    app_env: pytest.MonkeyPatch, password_value: str | None
) -> None:
    if password_value is not None:
        app_env.setenv("DEMO_PASSWORD", password_value)

    at = _run_app()

    assert _titles(at) == [GATE_TITLE]
    assert not at.text_input, "no password form should be offered without a configured password"
    assert not at.chat_input, "chat must stay hidden when auth is misconfigured"
    assert any("DEMO_PASSWORD is not set" in error.value for error in at.error)


def test_former_fallback_password_is_rejected_when_unset(app_env: pytest.MonkeyPatch) -> None:
    at = _run_app()
    assert not at.text_input
    assert APP_TITLE not in _titles(at)
    assert FORMER_FALLBACK_PASSWORD not in Path(APP_PATH).read_text(encoding="utf-8")


def test_correct_password_unlocks_and_wrong_password_does_not(
    app_env: pytest.MonkeyPatch,
) -> None:
    app_env.setenv("DEMO_PASSWORD", "s3cret-value")

    at = _run_app()
    assert _titles(at) == [GATE_TITLE]
    assert len(at.text_input) == 1

    at.text_input[0].input(FORMER_FALLBACK_PASSWORD).run()
    assert _titles(at) == [GATE_TITLE]
    assert any("Incorrect password" in error.value for error in at.error)

    at.text_input[0].input("s3cret-value").run()
    assert APP_TITLE in _titles(at)
    assert GATE_TITLE not in _titles(at)
    assert at.chat_input


def test_local_opt_out_renders_app_without_gate_on_loopback(
    app_env: pytest.MonkeyPatch, server_address
) -> None:
    server_address(LOOPBACK)
    app_env.setenv("DEMO_AUTH_DISABLED", "true")

    at = _run_app()

    assert APP_TITLE in _titles(at)
    assert not at.text_input


@pytest.mark.parametrize("address", [None, "0.0.0.0"])
def test_opt_out_on_network_facing_server_blocks_app(
    app_env: pytest.MonkeyPatch, server_address, address: str | None
) -> None:
    server_address(address)
    app_env.setenv("DEMO_AUTH_DISABLED", "true")

    at = _run_app()

    assert _titles(at) == [GATE_TITLE]
    assert not at.text_input
    assert not at.chat_input
    assert any("only allowed when Streamlit listens" in error.value for error in at.error)


def test_app_refuses_explicitly_configured_published_password(
    app_env: pytest.MonkeyPatch,
) -> None:
    app_env.setenv("DEMO_PASSWORD", FORMER_FALLBACK_PASSWORD)

    at = _run_app()

    assert _titles(at) == [GATE_TITLE]
    assert not at.text_input
    assert not at.chat_input
    assert any("published in this repository" in error.value for error in at.error)


def test_unlocked_session_relocks_when_password_changes(app_env: pytest.MonkeyPatch) -> None:
    app_env.setenv("DEMO_PASSWORD", "first-value")
    at = _run_app()
    at.text_input[0].input("first-value").run()
    assert at.chat_input

    app_env.setenv("DEMO_PASSWORD", "second-value")
    at.run()

    assert _titles(at) == [GATE_TITLE]
    assert not at.chat_input
    assert len(at.text_input) == 1


def test_unlocked_session_relocks_when_configuration_breaks(
    app_env: pytest.MonkeyPatch,
) -> None:
    app_env.setenv("DEMO_PASSWORD", "first-value")
    at = _run_app()
    at.text_input[0].input("first-value").run()
    assert at.chat_input

    app_env.delenv("DEMO_PASSWORD")
    at.run()

    assert _titles(at) == [GATE_TITLE]
    assert not at.chat_input
    assert any("DEMO_PASSWORD is not set" in error.value for error in at.error)


def test_opt_out_on_cloud_run_still_blocks_app(
    app_env: pytest.MonkeyPatch, server_address
) -> None:
    server_address(LOOPBACK)
    app_env.setenv("DEMO_AUTH_DISABLED", "true")
    app_env.setenv("K_SERVICE", "policypulse-frontend")

    at = _run_app()

    assert _titles(at) == [GATE_TITLE]
    assert not at.chat_input
    assert any("not allowed on Cloud Run" in error.value for error in at.error)
