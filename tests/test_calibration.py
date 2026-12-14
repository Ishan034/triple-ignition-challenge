"""Limit calibration: leave-one-out quantiles and the batch-level false-alarm budget."""

from dataclasses import replace

import numpy as np
import pytest

from contamination.ingest import validate_measurements
from contamination.monitor import (
    DEFAULT_CONFIG,
    _held_out_exceed,
    calibration_alert_rate,
    fit_reference,
)
from contamination.synthetic import generate_dataset
from contamination.value import ValueInputs, estimate


@pytest.fixture(scope="module")
def data():
    ds = generate_dataset(
        n_reference=20, n_test_normal=0, n_slow_growth=0, n_contamination=0,
        n_sensor_spike=0, n_do_drift=0, seed=3,
    )  # fmt: skip
    m = validate_measurements(ds.measurements).measurements
    return m, sorted(m["batch_id"].unique())


def test_max_calibration_lets_no_approved_batch_alert(data):
    m, ids = data
    ref = fit_reference(m, ids, replace(DEFAULT_CONFIG, false_alarm_budget=None))
    assert ref.calibration["approved_batches_alerting"] == []


def test_budget_is_checked_on_limits_set_without_each_batch(data):
    # In-sample, a limit at the worst approved batch never alerts, so it says nothing
    # about new batches. The budget is checked against limits set without each batch.
    m, ids = data
    ref = fit_reference(m, ids, replace(DEFAULT_CONFIG, false_alarm_budget=0.1))
    cal = ref.calibration
    assert cal["budget_met"] and len(cal["nested_loo_alerting"]) <= 0.1 * len(ids)
    for d in DEFAULT_CONFIG.detectors:
        assert cal["quantiles"][d] <= 1.0 and cal["margins"][d] >= DEFAULT_CONFIG.calibration_margin


def test_small_reference_budget_is_never_below_one_batch(data):
    # With 10 batches a 5% budget would allow no approved batch to alert at all.
    m, ids = data
    few = sorted(set(ids))[:10]
    ref = fit_reference(m[m["batch_id"].isin(few)], few, DEFAULT_CONFIG)
    assert ref.calibration["effective_budget"] == pytest.approx(0.1)
    assert len(ref.calibration["nested_loo_alerting"]) <= 1


def test_held_out_limit_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(200):
        v = rng.gamma(2.0, size=int(rng.integers(3, 40)))
        q, mg, default = rng.choice([1.0, 0.955, 0.8]), rng.choice([1.0, 1.1, 1.37]), 1.5
        brute = [v[i] > max(default, mg * np.quantile(np.delete(v, i), q)) for i in range(len(v))]
        assert (np.array(brute) == _held_out_exceed(v, q, mg, default)).all()


@pytest.mark.parametrize("budget", [0.05, 0.2])
def test_budget_holds_for_any_alert_across_all_detectors(data, budget):
    # The budget is per batch over every detector in use, not per detector: with several
    # detectors the chance that any one fires must not add up past the budget.
    m, ids = data
    ref = fit_reference(m, ids, replace(DEFAULT_CONFIG, false_alarm_budget=budget))
    k, n, b = calibration_alert_rate(ref)
    assert n == len(set(ids)) and b == budget
    assert k <= budget * n


def test_value_estimate_is_plain_arithmetic():
    v = ValueInputs(
        batches_per_year=100, contamination_rate=0.05, lost_batch_cost=1000,
        running_cost_per_hour=10, hours_earlier=5, share_from_shared_source=0.5,
        later_batches_saved_per_source=2, tests_avoided_per_case=1, test_cost=100,
        good_batches_saved_per_year=1, false_alarm_share=0.1, cost_per_false_alarm=20,
    )  # fmt: skip
    t = estimate(v).set_index("mechanism")["value_per_year"]
    assert t["Later batches spared by finding a shared source"] == pytest.approx(5 * 0.5 * 2 * 1000)
    assert t["Doomed batches stopped earlier"] == pytest.approx(5 * 5 * 10)
    assert t["Cost of checking false alarms"] == pytest.approx(-95 * 0.1 * 20)
    assert t["Net value per year"] == pytest.approx(t.drop("Net value per year").sum())


def test_uncertainty_ranges():
    from contamination.uncertainty import median_interval, rate, wilson

    lo, hi = wilson(8, 10)
    assert 0.44 < lo < 0.5 and 0.93 < hi < 0.95
    assert wilson(0, 40)[0] == 0.0 and wilson(10, 10)[1] == pytest.approx(1.0)
    assert rate(8, 10) == "8/10 (49–94%)"
    m, lo, hi = median_interval([1.0, 2.0, 3.0, 4.0, 5.0])
    assert m == 3.0 and lo <= m <= hi


def test_pca_benchmark_flags_a_broken_correlation():
    import numpy as np
    import pandas as pd

    from contamination.multivariate import PCAModel, alert_hours, calibrate

    rng = np.random.default_rng(0)

    def batch(b, broken=False):
        a = rng.normal(0, 1, (30, 1))
        z = np.hstack([a, a + rng.normal(0, 0.1, (30, 1)), rng.normal(0, 1, (30, 1))])
        if broken:
            z[20:, 1] -= 4  # the two linked signals stop moving together
        idx = pd.MultiIndex.from_product([[b], np.arange(30.0)], names=["batch_id", "hour"])
        return pd.DataFrame(z, index=idx, columns=["x", "y", "w"])

    z_ref = pd.concat([batch(f"R{i}") for i in range(20)])
    model, limits, q = calibrate(z_ref, budget=0.05)
    assert isinstance(model, PCAModel) and 0.8 <= q <= 1.0
    hits = alert_hours(model, limits, batch("F", broken=True))
    assert len(hits) and hits["hour"].min() >= 20 and hits["top_variable"].iloc[0] in ("x", "y")
