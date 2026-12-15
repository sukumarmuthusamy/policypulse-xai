"""Render the frontend inside its built image and check the demo password gate.

CI pipes this file into `python -` in the frontend container, so it runs against the
image's own installed packages. Settings come from the environment:

- EXPECT: "password_form" (gate offered and the configured password unlocks the app,
  which then reaches the backend) or "error:<text>" (no form, chat hidden, error shown).
- SERVER_ADDRESS: the address the image's Streamlit command listens on.
"""

from __future__ import annotations

import os

from streamlit import config
from streamlit.testing.v1 import AppTest

GATE_TITLE = "PolicyPulse Demo Access"

expect = os.environ["EXPECT"]
config.set_option("server.address", os.environ.get("SERVER_ADDRESS") or None)

at = AppTest.from_file("frontend/streamlit_app.py", default_timeout=60).run()
titles = [title.value for title in at.title]
errors = [error.value for error in at.error]
print(f"expect={expect!r} titles={titles} errors={errors} password_inputs={len(at.text_input)}")

assert not at.exception, [exc.value for exc in at.exception]
assert titles == [GATE_TITLE], titles
assert not at.chat_input, "chat must stay hidden before the gate is passed"

if expect == "password_form":
    assert len(at.text_input) == 1 and not errors
    at.text_input[0].input("not-the-password").run()
    assert not at.chat_input and any("Incorrect password" in e.value for e in at.error)

    at.text_input[0].input(os.environ["DEMO_PASSWORD"]).run()
    assert at.chat_input, "the configured password should unlock the chat"
    sidebar_success = [s.value for s in at.sidebar.success]
    print(f"unlocked; sidebar success={sidebar_success}")
    assert "Backend connected" in sidebar_success, "frontend could not reach the backend"
elif expect.startswith("error:"):
    assert not at.text_input, "no password form without a valid configuration"
    assert any(expect.removeprefix("error:") in e for e in errors), errors
else:
    raise SystemExit(f"unknown EXPECT {expect!r}")

print("OK")
