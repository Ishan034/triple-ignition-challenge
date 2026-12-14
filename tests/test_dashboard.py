"""Smoke tests: every dashboard page renders without errors on the synthetic campaign."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = str(ROOT / "app" / "dashboard.py")

pytestmark = pytest.mark.skipif(
    not (ROOT / "data" / "synthetic" / "measurements.csv").exists(),
    reason="synthetic data not generated",
)


STEPS = ("Monitor", "Investigate", "Diagnose", "Act", "Evaluate")


def _app(view: str, dataset: str = "Synthetic demo (simulated contamination)") -> AppTest:
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    at.sidebar.selectbox[0].set_value(dataset)
    at.run()
    at.sidebar.radio(key="step" if view in STEPS else "setup").set_value(view)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def _click(at: AppTest, label: str) -> None:
    next(b for b in at.button if b.label == label).click()
    at.run()
    assert not at.exception, [e.message for e in at.exception]


def test_sidebar_is_the_five_step_workflow():
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert at.sidebar.radio(key="step").options == [f"{i}. {s}" for i, s in enumerate(STEPS, 1)]
    assert at.sidebar.radio(key="setup").value is None
    assert [h.value for h in at.header] == ["1. Monitor"]
    assert any(e.label == "Settings" for e in at.sidebar.expander)


def test_monitor_page():
    at = _app("Monitor")
    assert [m.label for m in at.metric] == [
        "Batches monitored",
        "Need attention",
        "Contamination suspected",
    ]
    banner = next(e.value for e in at.error if "need attention" in e.value)
    # Only alerts count as needing attention; slow starters and shared-source batches
    # are listed apart, at lower levels.
    assert "batches need attention** (6 act now," in banner
    assert "to watch (expected process variation)" in banner
    assert "4 at risk through a shared source (no alert)" in banner
    assert any(s.value == "Act now" for s in at.subheader)
    assert at.dataframe
    at.toggle(key="monitor_details").set_value(True).run()
    assert "Strong source leads" in [m.label for m in at.metric]


def test_investigate_from_monitor_and_walk_the_steps():
    at = _app("Monitor")
    _click(at, "Investigate")  # first "Act now" row
    batch = at.session_state["batch_pick"]
    assert at.sidebar.radio(key="step").value == "Investigate"
    assert at.header[0].value == "2. Investigate"
    assert any(c.value == "Why it was flagged" for c in at.caption)
    assert any(batch in c.value and "step 2 of 5" in c.value for c in at.caption)
    for step in ("Diagnose", "Act", "Evaluate"):
        _click(at, f"Next: {step} →")
        assert at.sidebar.radio(key="step").value == step
    at.sidebar.radio(key="step").set_value("Diagnose").run()
    assert at.selectbox(key="batch_pick").value == batch  # the batch survives other steps


def test_investigate_replay():
    at = _app("Investigate")
    at.toggle(key="replay").set_value(True).run()
    assert not at.exception
    at.slider(key="as_of").set_value(20.0).run()
    assert not at.exception


def test_diagnose_page():
    at = _app("Diagnose")
    assert any(c.value == "Leading explanation" for c in at.caption)
    assert any(s.value == "Explanations" for s in at.subheader)
    assert any(i.value.startswith("**Next check:") for i in at.info)
    assert any("first leading at (h)" in str(df.value.columns.tolist()) for df in at.dataframe)


def test_act_page_feedback_and_escalation():
    at = _app("Act")
    verdict = next(r for r in at.radio if r.label == "Verdict")
    verdict.set_value("false alarm")
    next(t for t in at.text_input if t.label.startswith("Note (")).set_value("probe recalibrated")
    _click(at, "Save feedback")
    assert any("false alarm" in str(df.value.to_dict()) for df in at.dataframe)
    summary = next(t for t in at.text_area if t.label.startswith("Summary to send"))
    assert "Contamination evidence:" in summary.value
    _click(at, "Log escalation")
    assert any("escalate" in str(df.value.to_dict()) for df in at.dataframe)


def test_act_page_request_check_and_flag_all():
    at = _app("Act")
    _click(at, "Request check")
    assert any(e.label == "Actions log (1 open)" for e in at.expander)
    next(b for b in at.button if b.label.startswith("Flag all")).click()
    at.run()
    assert not at.exception
    assert not any(e.label == "Actions log (1 open)" for e in at.expander)
    at.sidebar.radio(key="step").set_value("Monitor").run()
    assert any("open action" in e.value for e in at.error)


def test_evaluate_page():
    at = _app("Evaluate")
    assert [s.value for s in at.subheader][:1] == ["1 · Detection timing"]
    assert "Median lead over today's method" in [m.label for m in at.metric]
    values = {m.label: m.value for m in at.metric}
    # The budget is checked on approved batches (nested leave-one-out) and, separately,
    # on held-out normal batches; deliberate slow starters are not counted as false alarms.
    assert values["Calibration: approved batches alerting"].startswith("1/30")
    assert values["Held-out normal batches with any alert"].startswith("0/10")
    assert values["Expected-variation batches flagged"] == "3/3"
    assert any("comes from only 10 normal batches" in c.value for c in at.caption)
    assert any("Cluster" in md.value for md in at.markdown)  # source-tracing patterns
    assert any(m.label.startswith("Net value per year") for m in at.metric)


def test_value_maverickx_defaults():
    at = _app("Evaluate")
    pick = next(s for s in at.selectbox if s.label == "Pre-fill from")
    pick.set_value("MaverickX draft profile")
    at.run()
    assert not at.exception
    assert any("Not yet confirmed" in w.value for w in at.warning)


def test_about_page():
    at = _app("How it works")
    assert at.sidebar.radio(key="step").value is None
    assert any("Limits" in h.value for h in at.subheader)
    assert any(md.value == "**5. Evaluate**" for md in at.markdown)


def test_load_page():
    at = _app("Load your data")
    assert any(h.value == "Load your data" for h in at.header)


@pytest.mark.parametrize(
    "dataset",
    [
        "IndPenSim (simulated penicillin, equipment faults)",
        "Erythromycin plant (real batches, no labels)",
    ],
)
def test_external_datasets_open(dataset):
    at = _app("Monitor", dataset)
    assert any(m.label == "Batches monitored" for m in at.metric)
    assert any("approved batches (reference_batches.txt" in c.value for c in at.sidebar.caption)


@pytest.fixture(autouse=True)
def _records_in_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("CONTAMINATION_RECORDS", str(tmp_path / "records"))


def test_feedback_and_checks_survive_a_new_session():
    at = _app("Act")
    next(r for r in at.radio if r.label == "Verdict").set_value("real issue")
    _click(at, "Save feedback")
    _click(at, "Add result")
    fresh = _app("Evaluate")  # a new browser session
    assert any("feedback on alerts:** 1 reviewed" in md.value for md in fresh.markdown)
    assert any("1 check results, 1 alert verdicts" in md.value for md in fresh.sidebar.markdown)


def test_false_alarm_budget_slider():
    at = _app("Monitor")
    at.sidebar.select_slider[0].set_value(0.10)
    at.run()
    assert not at.exception
    assert any("false-alarm budget 10%" in c.value for c in at.sidebar.caption)


@pytest.mark.parametrize("step", ["Investigate", "Diagnose", "Act"])
def test_long_batch_opens(step):
    """IndPenSim batches run past 200 h; every batch step must still render."""
    at = _app(step, "IndPenSim (simulated penicillin, equipment faults)")
    at.selectbox(key="batch_pick").set_value("P091")
    at.run()
    assert not at.exception, [e.message for e in at.exception]


def test_default_dataset_is_the_synthetic_demo():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    assert at.sidebar.selectbox[0].value == "Synthetic demo (simulated contamination)"
    assert not at.sidebar.text_input  # no free-text folder unless "Other folder…" is chosen


def test_parallel_sessions_on_a_cold_process():
    """Waking a sleeping app starts several sessions at once in one process. None may
    purge the model while another is still importing it (that raised AttributeError /
    KeyError inside the imports)."""
    import sys
    import threading

    errors = []

    def session():
        at = AppTest.from_file(APP, default_timeout=180)
        at.run()
        errors.extend(e.message for e in at.exception)

    for _ in range(2):
        for m in [m for m in sys.modules if m == "contamination" or m.startswith("contamination.")]:
            del sys.modules[m]
        threads = [threading.Thread(target=session) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert not errors, errors


def test_act_page_investigation_report():
    at = _app("Act")
    next(b for b in at.button if b.label == "Generate investigation report").click()
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    assert any(c.value.startswith("Generated ") for c in at.caption)
    preview = next(e for e in at.expander if e.label == "Preview")
    assert any("## 2. Timeline" in md.value for md in preview.markdown)
