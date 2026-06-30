"""UI tests using Streamlit's official AppTest framework (scripted clicks,
no browser needed). Runs fully offline against demo-mode fixtures.

test_form_keeps_sample_values_after_submit is a regression test for a real
bug: the Subject/Body fields were populated via a recomputed `value=`
default on every rerun, which silently reset to "" on the exact rerun
triggered by the form's own submit button (since no sample button was
pressed *that* rerun). Fixed by keying the widgets to st.session_state
instead of recomputing a default each run.
"""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parent.parent / "ui" / "streamlit_app.py"


def _click_button(at: AppTest, label_substring: str) -> AppTest:
    button = next(b for b in at.button if label_substring in b.label)
    return button.click().run(timeout=30)


def test_form_keeps_sample_values_after_submit():
    at = AppTest.from_file(str(APP_PATH))
    at.run(timeout=30)

    at = _click_button(at, "Dashboard stuck loading")
    assert at.text_input(key="ticket_subject").value == "Dashboard stuck loading"

    at = _click_button(at, "Process ticket")

    # The fields must still hold the sample's values after submission --
    # this is exactly what broke before the session_state fix.
    assert at.text_input(key="ticket_subject").value == "Dashboard stuck loading"
    assert at.text_area(key="ticket_body").value.startswith("Our main dashboard")
    assert not at.warning  # no "please fill in both fields" warning
    assert at.success  # the ticket actually got processed


def test_switching_samples_before_submit_uses_the_latest_one():
    at = AppTest.from_file(str(APP_PATH))
    at.run(timeout=30)

    at = _click_button(at, "Charged twice this month")
    at = _click_button(at, "real-time refresh")
    assert at.text_input(key="ticket_subject").value == "Any plan to add real-time refresh?"

    at = _click_button(at, "Process ticket")
    assert at.text_input(key="ticket_subject").value == "Any plan to add real-time refresh?"


def test_manual_ticket_without_a_sample_click_still_submits():
    at = AppTest.from_file(str(APP_PATH))
    at.run(timeout=30)

    at.text_input(key="ticket_subject").input("Manual subject").run(timeout=30)
    at.text_area(key="ticket_body").input("Manual body text.").run(timeout=30)
    at = _click_button(at, "Process ticket")

    # No "please fill in both fields" warning -- any other warning (e.g. an
    # "escalated to a human" result banner) is a legitimate outcome here.
    assert not any("fill in both" in w.value for w in at.warning)
    assert at.text_input(key="ticket_subject").value == "Manual subject"
