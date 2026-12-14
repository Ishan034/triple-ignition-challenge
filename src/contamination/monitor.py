"""Phase I (fit) and Phase II (monitor) for the anomaly-detection layer.

* :func:`fit_reference` builds the reference from approved normal batches and
  calibrates each detector's limit per variable. The calibration is leave-one-out:
  each approved batch is scored against a reference built *without* it, giving one
  peak statistic per batch. The limit is a margin above a percentile of those peaks,
  and never below the textbook default. With a false-alarm budget, the percentile and
  margin per detector are chosen so that, checking each approved batch against limits
  set *without* it (nested leave-one-out, as for a new batch), at most the budget's
  share of batches would alert on any detector. The limits are then frozen into the
  versioned profile.
* :func:`monitor` scores batches against a frozen profile and returns structured
  alerts. With ``as_of_h`` it only uses results available by that elapsed hour, as
  the system would have seen them at that point in the batch.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .alerts import Alert
from .detectors import (
    ALGORITHM_VERSION,
    DETECTORS,
    default_limits,
    loop_check,
    own_baseline_change,
    statistics,
)
from .ingest import valid_values
from .reference import ReferenceProfile, build_reference, reference_hours
from .schema import VARIABLES

NO_EVIDENCE = "none recorded (no independent test results supplied)"
# Detectors whose limits the false-alarm budget tightens. Single readings (robust
# threshold) and changes within a batch (shift) have heavy-tailed peaks across normal
# batches, so their worst batch overstates the limit; EWMA and CUSUM on the raw z
# accumulate each batch's persistent offset, so tightening them mostly adds false alarms.
BUDGETED = ("robust_threshold", "shift", "linked_shift")
LINKED_SMOOTH = 6  # readings averaged in the linked-shift statistic


@dataclass(frozen=True)
class MonitorConfig:
    window_h: float = 1.0
    min_reference_batches: int = 5
    robust_limit: float = 4.0
    ewma_lambda: float = 0.2
    ewma_L: float = 3.0
    cusum_k: float = 0.5
    cusum_h: float = 5.0
    calibration_margin: float = 1.1
    # Percentile of the approved batches' leave-one-out peaks that sets each limit.
    # 1.0 takes the single worst approved batch, so one outlier in the reference
    # widens the limit for everyone; a lower value accepts that a few approved
    # batches would have alerted, in exchange for tighter limits. The robust threshold
    # reacts to single readings, so its worst batch is usually one glitch; EWMA and
    # CUSUM accumulate, so their peaks reflect a whole trajectory. Hence two settings.
    calibration_quantile: float = 1.0  # EWMA and CUSUM
    threshold_calibration_quantile: float = 1.0  # robust threshold (starting point)
    # Share of *new* normal batches allowed to alert on any detector, estimated by nested
    # leave-one-out (each approved batch against limits set without it). Detectors start
    # at their tightest setting and the one behind most alerts is loosened until the
    # budget holds: budgeted detectors may sit below the worst approved batch, the others
    # widen their margin above it. None keeps the quantiles and margin as given.
    false_alarm_budget: float | None = 0.05
    corroboration_window_h: float = 3.0
    # Control-loop check: a controller counts as pushing back when its output's robust z
    # in the correcting direction is at least this.
    loop_response_z: float = 1.0
    # "shift" (change from the batch's own recent past) is available but off by default:
    # it doubled the catch rate for simulated contamination on IndPenSim batches, but on
    # the real erythromycin plant it raised flagged batches from 9% to 39%
    # (docs/external-validation.md). Add it per process once its false alarms are known.
    detectors: tuple[str, ...] = ("robust_threshold", "ewma", "cusum", "linked_shift", "loop_check")
    # Growth-phase alignment: compare each batch with the reference at the same growth
    # stage instead of the same clock hour (see reference.py). None = clock time (the
    # default); "auto" = the process's phase-marker signal from the knowledge base
    # (resolved by pipeline.resolve_config); or a variable name.
    align: str | None = None
    # Small-reference mode: below this many approved batches (e.g. a handful of prototype
    # runs), an hour needs fewer reference batches to be scored (see min_support), so
    # leave-one-out calibration still works, and every alert says the reference is small.
    # Larger references are unaffected.
    small_reference_below: int = 15


DEFAULT_CONFIG = MonitorConfig()


def min_support(config: MonitorConfig, n_reference: int) -> int:
    """Reference batches needed at an hour for it to be scored. With a full reference
    this is ``min_reference_batches``; with a small one (below
    ``small_reference_below``) it is relaxed to all but one batch, never below 3: with
    5 approved batches, each leave-one-out reference has 4, and requiring 5 would leave
    the calibration with nothing to score."""
    if n_reference >= config.small_reference_below:
        return config.min_reference_batches
    return max(3, min(config.min_reference_batches, n_reference - 1))


@dataclass
class MonitorResult:
    scores: pd.DataFrame
    alerts: list[Alert]
    summary: pd.DataFrame

    def alerts_frame(self) -> pd.DataFrame:
        return pd.DataFrame([a.to_dict() for a in self.alerts])


def score(
    measurements: pd.DataFrame, reference: ReferenceProfile, config: MonitorConfig
) -> pd.DataFrame:
    """Robust z and detector statistics for every valid observation."""
    data = valid_values(measurements)
    data = data[data["variable"].isin(VARIABLES.keys())]
    data = data.sort_values(["batch_id", "variable", "elapsed_h"]).copy()
    data["ref_hour"] = reference_hours(data, reference)
    data["phase_shift_h"] = data["elapsed_h"] - data["ref_hour"]
    ref = reference.lookup(data["variable"], data["ref_hour"])
    data["ref_median"] = ref["median"]
    data["ref_scale"] = ref["scale"]
    data["ref_n_batches"] = ref["n_batches"]
    data["z"] = (data["value"] - data["ref_median"]) / data["ref_scale"]
    # Where too few reference batches cover this hour (e.g. a batch running longer than
    # almost all approved batches), there is no meaningful "normal" to compare with:
    # no score, so no alert. The batch summary reports the coverage gap instead.
    data["beyond_reference"] = data["ref_n_batches"].fillna(0) < min_support(
        config, len(reference.batch_ids)
    )
    data.loc[data["beyond_reference"], "z"] = np.nan

    stat_cols = {d: np.full(len(data), np.nan) for d in DETECTORS}
    positions = np.arange(len(data))
    for idx in data.groupby(["batch_id", "variable"], sort=False).indices.values():
        stats = statistics(
            data["z"].to_numpy()[idx],
            config.ewma_lambda,
            config.cusum_k,
            data["elapsed_h"].to_numpy()[idx],
        )
        for d, values in stats.items():
            stat_cols[d][positions[idx]] = values
    for d, values in stat_cols.items():
        data[f"stat_{d}"] = values
    data = data.reset_index(drop=True)
    _loop_statistics(data, reference.params.get("control_loops", {}), config)
    _linked_statistics(data, reference.params.get("linked_shift"))
    return data


def _smoothed_changes(data: pd.DataFrame, signals: list[str]) -> pd.DataFrame:
    """(batch_id, hour) x signal: change from the batch's own past, smoothed."""
    parts = []
    sel = data[data["variable"].isin(signals)]
    for (b, v), g in sel.groupby(["batch_id", "variable"], sort=False):
        d = own_baseline_change(g["z"].to_numpy(), g["elapsed_h"].to_numpy())
        dm = pd.Series(d).rolling(LINKED_SMOOTH, min_periods=LINKED_SMOOTH).mean().to_numpy()
        parts.append(
            pd.DataFrame({"batch_id": b, "variable": v, "hour": g["elapsed_h"].round(), "dm": dm})
        )
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts).pivot_table(
        index=["batch_id", "hour"], columns="variable", values="dm", aggfunc="mean"
    )


def linked_scales(data: pd.DataFrame, signals: list[str]) -> dict[str, float]:
    """Normal spread (1.4826 x MAD) of each signal's smoothed change, from scored
    approved batches; it puts the signals on one scale."""
    dm = _smoothed_changes(data, signals)
    out = {}
    for v in signals:
        x = dm[v].dropna().to_numpy() if v in dm else np.array([])
        if len(x):
            out[v] = max(float(1.4826 * np.median(np.abs(x - np.median(x)))), 1e-6)
    return out


def _linked_statistics(data: pd.DataFrame, linked: dict | None) -> None:
    """Fill ``stat_linked_shift`` (second-largest scaled change in the group) on the
    rows of the group's first signal, and name the signals that moved (in place)."""
    data["linked_detail"] = ""
    if not linked or len(linked["scales"]) < 2:
        return
    signals = [v for v in linked["signals"] if v in linked["scales"]]
    dm = _smoothed_changes(data, signals)
    if dm.empty:
        return
    scaled = dm.reindex(columns=signals).abs() / pd.Series(linked["scales"])[signals]
    values = scaled.to_numpy()
    filled = np.where(np.isfinite(values), values, -np.inf)
    order = np.argsort(-filled, axis=1)
    second = np.take_along_axis(filled, order[:, 1:2], axis=1).ravel()
    second[np.isfinite(values).sum(axis=1) < 2] = np.nan
    names = np.array(signals)[order[:, :2]]
    table = pd.DataFrame(
        {
            "stat": second,
            "detail": [f"{a}, {b}" for a, b in names],
        },
        index=scaled.index,
    )
    anchor = data.index[data["variable"] == signals[0]]
    key = pd.MultiIndex.from_arrays(
        [data.loc[anchor, "batch_id"], data.loc[anchor, "elapsed_h"].round()]
    )
    found = table.reindex(key)
    data.loc[anchor, "stat_linked_shift"] = found["stat"].to_numpy()
    data.loc[anchor, "linked_detail"] = found["detail"].fillna("").to_numpy()


def _loop_statistics(data: pd.DataFrame, loops: dict, config: MonitorConfig) -> None:
    """Fill ``stat_loop_check`` on controlled-variable rows (in place)."""
    for controlled, (effort, raises) in loops.items():
        rows = data.index[data["variable"] == controlled]
        if not len(rows):
            continue
        c = data.loc[rows, ["batch_id", "elapsed_h", "z"]].reset_index()
        e = data.loc[data["variable"] == effort, ["batch_id", "elapsed_h", "z"]]
        e = e.rename(columns={"z": "z_effort", "elapsed_h": "effort_h"})
        merged = pd.merge_asof(
            c.sort_values("elapsed_h"),
            e.sort_values("effort_h"),
            left_on="elapsed_h",
            right_on="effort_h",
            by="batch_id",
            direction="nearest",
            tolerance=1.0,
        ).set_index("index")
        # The output that corrects a low reading is "more" when it raises the variable.
        sign = np.where((merged["z"] < 0) == bool(raises), 1.0, -1.0)
        push = sign * merged["z_effort"].to_numpy()
        data.loc[merged.index, "stat_loop_check"] = loop_check(
            merged["z"].to_numpy(), push, config.loop_response_z
        )


def loo_peak_statistics(
    measurements: pd.DataFrame,
    approved: list[str],
    config: MonitorConfig,
    control_loops: dict | None = None,
    linked: dict | None = None,
) -> dict[str, dict[str, dict[str, float]]]:
    """Per detector and variable: each approved batch's peak |statistic| when scored
    against a reference built without it (batch id -> peak)."""
    peaks: dict[str, dict[str, dict[str, float]]] = {
        d: {v: {} for v in VARIABLES} for d in DETECTORS
    }
    for held_out in approved:
        ref = build_reference(
            measurements,
            [b for b in approved if b != held_out],
            config.window_h,
            control_loops,
            linked,
            config.align,
        )
        s = score(measurements[measurements["batch_id"] == held_out], ref, config)
        for d in DETECTORS:
            batch_peaks = s.groupby("variable")[f"stat_{d}"].apply(
                lambda x: np.nanmax(np.abs(x)) if x.notna().any() else np.nan
            )
            for v, peak in batch_peaks.items():
                if np.isfinite(peak):
                    peaks[d][v][held_out] = float(peak)
    return peaks


MAX_MARGIN = 4.0  # widest margin above the worst approved batch the budget may choose


def _limits(peaks, quantiles: dict[str, float], defaults: dict, margins: dict) -> dict:
    return {
        d: {
            v: round(
                max(
                    defaults[d],
                    margins[d] * float(np.quantile(list(peaks[d][v].values()), quantiles[d]))
                    if peaks[d][v]
                    else 0.0,
                ),
                4,
            )
            for v in VARIABLES
        }
        for d in DETECTORS
    }


def _held_out_exceed(values: np.ndarray, q: float, margin: float, default: float) -> np.ndarray:
    """For each value: does it exceed max(default, margin * quantile of the *other*
    values)? The limit a batch faces is set without it, as for a new batch."""
    n = len(values)
    if n < 3:
        return np.zeros(n, bool)
    order = np.argsort(values, kind="stable")
    s = values[order]
    pos = q * (n - 2)  # position in the n-1 remaining values (numpy's linear method)
    lo = int(np.floor(pos))
    hi = min(lo + 1, n - 2)
    frac = pos - lo
    j = np.arange(n)[:, None]  # sorted index of the left-out value
    k = np.array([lo, hi])[None, :]
    picked = s[k + (k >= j)]  # remaining[k] = s[k] below j, s[k + 1] from j on
    quant = (1 - frac) * picked[:, 0] + frac * picked[:, 1]
    exceed_sorted = s > np.maximum(default, margin * quant)
    out = np.zeros(n, bool)
    out[order] = exceed_sorted
    return out


def _nested_alerting(peaks, detector: str, q: float, margin: float, default: float) -> set[str]:
    """Approved batches that would alert on ``detector`` against limits set without them."""
    out: set[str] = set()
    for pk in peaks[detector].values():
        if pk:
            ids = list(pk)
            hit = _held_out_exceed(np.array([pk[b] for b in ids], float), q, margin, default)
            out.update(b for b, h in zip(ids, hit, strict=True) if h)
    return out


def _settings(detector: str, start_q: float, margin: float) -> list[tuple[float, float]]:
    """(quantile, margin) settings from tightest to loosest."""
    tighten = (
        [(float(q), margin) for q in np.round(np.arange(0.8, start_q, 0.005), 3)]
        if detector in BUDGETED
        else []
    )
    widen = [(start_q, float(m)) for m in np.round(np.arange(margin, MAX_MARGIN + 1e-9, 0.05), 3)]
    return tighten + widen


def _alerting_batches(peaks, limits: dict, detectors) -> set[str]:
    return {
        b for d in detectors for v in VARIABLES for b, p in peaks[d][v].items() if p > limits[d][v]
    }


def calibration_alert_rate(reference: ReferenceProfile) -> tuple[int, int, float | None]:
    """(approved batches that would alert on any detector against limits set without
    them, approved batches, false-alarm budget).

    This nested leave-one-out count, over all detectors in use, is the calibration
    estimate for new batches that the budget is set on.
    It comes from the approved batches alone, so the rate on held-out normal batches is
    reported beside it. Profiles saved before 0.6.0 only hold the in-sample count."""
    cal = reference.calibration
    budget = cal.get("config", {}).get("false_alarm_budget")
    hits = cal.get("nested_loo_alerting", cal.get("approved_batches_alerting", []))
    return len(hits), len(reference.batch_ids), budget


def fit_reference(
    measurements: pd.DataFrame,
    approved_batch_ids,
    config: MonitorConfig = DEFAULT_CONFIG,
    control_loops: dict | None = None,
    linked_signals: list[str] | None = None,
) -> ReferenceProfile:
    """Phase I: build the reference and calibrate frozen per-variable limits.

    ``control_loops`` maps a controlled variable to (its controller output variable,
    whether raising the output raises the variable); it enables the loop check.
    ``linked_signals`` names physically linked signals for the linked-shift detector.
    """
    approved = sorted(set(approved_batch_ids))
    if len(approved) < config.min_reference_batches:
        raise ValueError(
            f"Need at least {config.min_reference_batches} approved batches, got {len(approved)}"
        )
    defaults = default_limits(
        config.ewma_lambda, config.ewma_L, config.robust_limit, config.cusum_h
    )
    quantiles = {
        d: config.threshold_calibration_quantile if d in BUDGETED else config.calibration_quantile
        for d in DETECTORS
    }
    if not all(0.5 <= q <= 1.0 for q in quantiles.values()):
        raise ValueError("calibration quantiles must be between 0.5 and 1.0")

    linked = None
    present = set(measurements["variable"])
    signals = [v for v in (linked_signals or []) if v in present]
    if len(signals) >= 2:
        base = build_reference(measurements, approved, config.window_h, align=config.align)
        scored = score(measurements[measurements["batch_id"].isin(approved)], base, config)
        scales = linked_scales(scored, signals)
        if len(scales) >= 2:
            linked = {"signals": [v for v in signals if v in scales], "scales": scales}
    peaks = loo_peak_statistics(measurements, approved, config, control_loops, linked)
    margins = {d: config.calibration_margin for d in DETECTORS}
    nested: set[str] = set()
    budget_met = None
    if config.false_alarm_budget is not None:
        # The budget is a batch-level rate for *new* batches: any alert, on any detector
        # in use. It is checked by nested leave-one-out (every approved batch against
        # limits set without it); checking against limits that include the batch always
        # passes at the worst batch and overstates how quiet the limits are on fresh
        # batches. Every detector starts at its tightest setting; while too many approved
        # batches would alert, the detector behind most of them is loosened one step.
        # So the budget goes to the detectors that stay quiet on normal batches.
        in_use = [d for d in DETECTORS if d in config.detectors]
        # With few approved batches a small budget cannot be checked: below 1/n it would
        # allow no approved batch to alert at all and push every limit out. At least one
        # batch is allowed, so the effective budget is never below 1/n (recorded).
        allowed = max(config.false_alarm_budget * len(approved), 1.0)
        options = {d: _settings(d, quantiles[d], config.calibration_margin) for d in in_use}
        step = dict.fromkeys(in_use, 0)
        cache: dict[tuple[str, int], set[str]] = {}

        def hits(d: str, i: int | None = None) -> set[str]:
            key = (d, step[d] if i is None else i)
            if key not in cache:
                q, m = options[d][key[1]]
                cache[key] = _nested_alerting(peaks, d, q, m, defaults[d])
            return cache[key]

        while True:
            nested = set().union(*(hits(d) for d in in_use)) if in_use else set()
            looser = [d for d in in_use if step[d] < len(options[d]) - 1 and hits(d)]
            if len(nested) <= allowed or not looser:
                break
            step[max(looser, key=lambda d: len(hits(d)))] += 1
        budget_met = len(nested) <= allowed  # False only if even the widest margins fail
        for d in in_use:
            quantiles[d], margins[d] = options[d][step[d]]
    thresholds = _limits(peaks, quantiles, defaults, margins)
    alerting = _alerting_batches(peaks, thresholds, config.detectors)
    calibration = {
        "method": (
            "leave-one-out over approved batches; limit = max(default, margin * "
            "quantile of per-batch peak |statistic|)"
            + (
                f"; quantile and margin per detector chosen so that, by nested leave-one-out, "
                f"at most {config.false_alarm_budget:.0%} of batches would alert on any "
                "detector (the detector behind most alerts is loosened first)"
                if config.false_alarm_budget is not None
                else ""
            )
        ),
        "quantiles": quantiles,
        "margins": margins,
        "default_limits": {k: round(v, 4) for k, v in defaults.items()},
        "loo_max_statistic": {
            d: {v: round(max(p.values()), 4) if p else 0.0 for v, p in vs.items()}
            for d, vs in peaks.items()
        },
        # Approved batches that would have alerted under the frozen limits: the price
        # of tighter limits, recorded so reviewers can see it.
        "approved_batches_alerting": sorted(alerting),
        # Approved batches that alert against limits set without them: the estimate of
        # the rate on new normal batches that the budget is checked on.
        "nested_loo_alerting": sorted(nested),
        "budget_met": budget_met,
        "effective_budget": (
            max(config.false_alarm_budget, 1 / len(approved))
            if config.false_alarm_budget is not None
            else None
        ),
        "config": asdict(config),
    }
    return build_reference(
        measurements, approved, config.window_h, control_loops, linked, config.align
    ).with_thresholds(thresholds, calibration)


def _episodes(exceed: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) index pairs of consecutive True runs."""
    runs, start = [], None
    for i, flag in enumerate(exceed):
        if flag and start is None:
            start = i
        if not flag and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(exceed) - 1))
    return runs


def monitor(
    measurements: pd.DataFrame,
    reference: ReferenceProfile,
    config: MonitorConfig = DEFAULT_CONFIG,
    as_of_h: float | None = None,
) -> MonitorResult:
    """Phase II: score batches against a frozen reference and raise structured alerts."""
    if not reference.thresholds:
        raise ValueError("Reference has no frozen thresholds; build it with fit_reference()")
    if as_of_h is not None:
        measurements = measurements[measurements["available_h"] <= as_of_h]
    scores = score(measurements, reference, config)

    alerts: list[Alert] = []
    for (batch_id, variable), g in scores.groupby(["batch_id", "variable"], sort=False):
        for d in config.detectors:
            if d not in reference.thresholds:  # a profile saved before this detector existed
                continue
            stat = g[f"stat_{d}"].to_numpy()
            limit = reference.thresholds[d][variable]
            exceed = np.nan_to_num(np.abs(stat), nan=0.0) > limit
            for s, e in _episodes(exceed):
                window = g.iloc[s : e + 1]
                peak = int(np.nanargmax(np.abs(window[f"stat_{d}"].to_numpy())))
                row = window.iloc[peak]
                alerts.append(
                    Alert(
                        batch_id=batch_id,
                        variable=variable,
                        detector=d,
                        stage=""
                        if pd.isna(window.iloc[0]["stage"])
                        else str(window.iloc[0]["stage"]),
                        start_h=float(window.iloc[0]["elapsed_h"]),
                        end_h=float(window.iloc[-1]["elapsed_h"]),
                        first_raised_h=float(window.iloc[0]["available_h"]),
                        n_points=len(window),
                        persistence="isolated" if len(window) == 1 else "persistent",
                        direction="high" if row[f"stat_{d}"] > 0 else "low",
                        peak_statistic=round(float(row[f"stat_{d}"]), 3),
                        limit=limit,
                        observed_at_peak=float(row["value"]),
                        reference_median_at_peak=float(row["ref_median"]),
                        reference_scale_at_peak=float(row["ref_scale"]),
                        robust_z_at_peak=round(float(row["z"]), 2),
                        algorithm_version=ALGORITHM_VERSION,
                        reference_version=reference.version,
                        detail=f"linked signals moving together: {row['linked_detail']}"
                        if d == "linked_shift"
                        else "",
                    )
                )

    _add_context(alerts, measurements, scores, config, len(reference.batch_ids))
    return MonitorResult(scores, alerts, summarise(alerts, measurements, scores))


def _add_context(
    alerts: list[Alert],
    measurements: pd.DataFrame,
    scores: pd.DataFrame,
    config: MonitorConfig,
    n_reference: int | None = None,
) -> None:
    """Corroborating variables and data-quality warnings near each alert."""
    w = config.corroboration_window_h
    by_batch: dict[str, list[Alert]] = {}
    for a in alerts:
        by_batch.setdefault(a.batch_id, []).append(a)
    flagged_rows = measurements[measurements["quality_flag"] != "valid"]

    for batch_id, batch_alerts in by_batch.items():
        bad = flagged_rows[flagged_rows["batch_id"] == batch_id]
        for a in batch_alerts:
            a.corroborating_variables = sorted(
                {
                    o.variable
                    for o in batch_alerts
                    if o.variable != a.variable
                    and o.start_h <= a.end_h + w
                    and o.end_h >= a.start_h - w
                }
            )
            near = bad[
                (bad["variable"] == a.variable)
                & bad["elapsed_h"].between(a.start_h - w, a.end_h + w)
            ]
            for flag, n in near.groupby("quality_flag").size().items():
                a.data_quality_warnings.append(f"{n} {flag} reading(s) within {w:g} h (excluded)")
            seg = scores[
                (scores["batch_id"] == batch_id)
                & (scores["variable"] == a.variable)
                & scores["elapsed_h"].between(a.start_h, a.end_h)
            ]
            if (seg["ref_n_batches"] < config.min_reference_batches).any():
                a.data_quality_warnings.append("reference built from few batches at this time")
            if n_reference is not None and n_reference < config.small_reference_below:
                a.data_quality_warnings.append(
                    f"small reference: only {n_reference} approved batches define normal"
                )


def summarise(
    alerts: list[Alert], measurements: pd.DataFrame, scores: pd.DataFrame
) -> pd.DataFrame:
    """One row per batch. Process deviation and contamination evidence are kept separate."""
    rows = []
    for batch_id in sorted(measurements["batch_id"].unique()):
        ba = [a for a in alerts if a.batch_id == batch_id]
        s = scores[scores["batch_id"] == batch_id]
        persistent_vars = sorted({a.variable for a in ba if a.persistence == "persistent"})
        if len(persistent_vars) >= 2:
            deviation = "substantially abnormal"
        elif ba:
            deviation = "abnormal"
        else:
            deviation = "within reference"
        first = min(ba, key=lambda a: a.first_raised_h) if ba else None
        m = measurements[measurements["batch_id"] == batch_id]
        rows.append(
            {
                "batch_id": batch_id,
                "process_deviation": deviation,
                "n_alerts": len(ba),
                "variables_flagged": ", ".join(sorted({a.variable for a in ba})),
                "persistent_variables": ", ".join(persistent_vars),
                "detectors_triggered": ", ".join(sorted({a.detector for a in ba})),
                "first_alert_raised_h": first.first_raised_h if first else np.nan,
                "first_alert_variable": first.variable if first else "",
                "max_abs_robust_z": round(float(np.nanmax(np.abs(s["z"]))), 2)
                if s["z"].notna().any()
                else np.nan,
                "non_valid_readings": int((m["quality_flag"] != "valid").sum()),
                "beyond_reference_from_h": float(s.loc[s["beyond_reference"], "elapsed_h"].min())
                if s["beyond_reference"].any()
                else np.nan,
                "contamination_evidence": NO_EVIDENCE,
            }
        )
    return pd.DataFrame(rows)
