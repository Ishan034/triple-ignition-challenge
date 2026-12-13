"""Growth-phase alignment and small-reference mode."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from contamination.monitor import DEFAULT_CONFIG, min_support
from contamination.pipeline import fit, load_campaign, resolve_config, run_campaign
from contamination.reference import marker_times, phase_shifts

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (ROOT / "data" / "synthetic" / "measurements.csv").exists(),
    reason="synthetic data not generated",
)
ALIGNED = replace(DEFAULT_CONFIG, align="auto")


@pytest.fixture(scope="module")
def campaign():
    return load_campaign(ROOT / "data" / "synthetic")


@pytest.fixture(scope="module")
def aligned(campaign):
    reference = fit(campaign, ALIGNED)
    return reference, run_campaign(campaign, reference, config=ALIGNED)


def test_clock_time_is_the_default(campaign):
    assert DEFAULT_CONFIG.align is None
    assert resolve_config(DEFAULT_CONFIG, campaign.kb).align is None
    assert resolve_config(ALIGNED, campaign.kb).align == "dissolved_oxygen"


def test_marker_separates_slow_growth(campaign, aligned):
    reference, _ = aligned
    a = reference.alignment
    assert a["variable"] == "dissolved_oxygen" and a["rising"] is False
    mk = marker_times(campaign.measurements, a).set_index("batch_id")["marker_h"]
    scen = campaign.outcomes.set_index("batch_id")["scenario"]
    slow, normal = mk[scen[mk.index] == "slow_growth"], mk[scen[mk.index] == "normal"]
    assert slow.min() > normal.max()  # slow starts are seen later


def test_shift_is_causal(campaign, aligned):
    """Before a batch's marker is known it is held at the end of the lag phase; after,
    it gets its marker shift. The same rows give the same shifts in a replay."""
    reference, _ = aligned
    a = reference.alignment
    m = campaign.measurements
    b = m[m["batch_id"] == "B036"].sort_values("available_h")
    known = marker_times(b, a)["marker_known_h"].iloc[0]
    shift = phase_shifts(b, a)
    after = b["available_h"].to_numpy() >= known
    final = shift[after]
    assert np.allclose(final, final[0]) and final[0] >= 3  # started late
    early = b[b["available_h"] < known]
    replay = phase_shifts(b[b["available_h"] <= known - 0.5], a)
    assert np.allclose(replay[: len(early)], shift[: len(early)])


def test_alignment_stops_flagging_slow_starts(campaign, aligned):
    _, result = aligned
    ov = result.overview(campaign).set_index("batch_id")
    scen = campaign.outcomes.set_index("batch_id")["scenario"]
    slow = [b for b in ov.index if scen[b] == "slow_growth"]
    contaminated = [b for b in ov.index if scen[b] == "contamination"]
    assert sum(ov.loc[b, "process_deviation"] == "within reference" for b in slow) >= 2
    assert all(ov.loc[b, "leading_explanation"] == "Biological contamination" for b in contaminated)


def test_min_support():
    c = DEFAULT_CONFIG
    assert min_support(c, 30) == c.min_reference_batches  # large references unchanged
    assert min_support(c, 15) == c.min_reference_batches
    assert min_support(c, 5) == 4 and min_support(c, 4) == 3 and min_support(c, 10) == 5


def test_five_batch_reference_still_calibrates(campaign):
    """With 5 approved batches, leave-one-out references have 4: they must still be
    scored, or the limits stay at their defaults and every normal batch alerts."""
    from contamination.diagnosis import diagnose
    from contamination.monitor import fit_reference

    m = campaign.measurements
    ref = fit_reference(
        m, campaign.reference_ids[:5], DEFAULT_CONFIG, linked_signals=["dissolved_oxygen", "ph"]
    )
    test = campaign.outcomes[campaign.outcomes["batch_id"].isin(campaign.monitored_ids)]
    normal = test.loc[test["scenario"] == "normal", "batch_id"].tolist()
    alerts = diagnose(m[m["batch_id"].isin(normal)], ref, DEFAULT_CONFIG).monitor_result.alerts
    flagged = {a.batch_id for a in alerts}
    assert len(flagged) <= len(normal) // 2
    assert (
        any("small reference: only 5" in w for a in alerts for w in a.data_quality_warnings)
        or not alerts
    )
