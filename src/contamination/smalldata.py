"""How few approved batches does the model need? Small-data evaluation.

MaverickX runs few prototype batches, so the reference may be built from 5 to 10
approved runs, not 30 or more. This module refits the model on random subsets of a
campaign's approved batches (5, 10, 20, ... of them) and scores the SAME held-out test
batches each time, so only the size of the reference changes. For each size it
reports, pooled over several random draws:

* held-out normal batches flagged (false alarms);
* abnormal batches caught at or after their onset, and hours from onset to alert;
* normal batches where contamination became the leading explanation (a wrong call);
* for contaminated batches, how often contamination is the leading explanation.

Datasets: the synthetic demo (simulated contamination), IndPenSim (simulated equipment
faults) and IndPenSim with a simulated contaminant (+20% and +40% effect sizes).
All are simulations: the results describe the software's behaviour as the reference
shrinks, not real-world detection performance.

    python -m contamination.smalldata                 # all datasets, default sizes
    python -m contamination.smalldata --quick         # fewer draws, for a fast look
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .diagnosis import diagnose
from .monitor import DEFAULT_CONFIG, MonitorConfig, fit_reference
from .uncertainty import median_text, rate

OUT = Path("outputs/small_data")
CAVEAT = (
    "SIMULATED DATA: these figures show how the software behaves as the number of "
    "approved reference batches shrinks. They are not real-world detection performance."
)


def _dataset(name: str):
    """(campaign, test measurements, truth) for a named dataset. ``truth`` has
    batch_id, category (normal | contamination | non_contamination_anomaly), onset_h
    and severity (contaminant effect size; NaN when not applicable)."""
    from .pipeline import load_campaign

    if name == "synthetic":
        camp = load_campaign("data/synthetic")
        truth = camp.outcomes[camp.outcomes["batch_id"].isin(camp.monitored_ids)]
        truth = truth[["batch_id", "category", "onset_h"]].assign(severity=np.nan)
        m = camp.measurements
        return camp, m[m["batch_id"].isin(camp.monitored_ids)], truth
    if name == "indpensim":
        camp = load_campaign("data/indpensim")
        truth = camp.outcomes[camp.outcomes["batch_id"].isin(camp.monitored_ids)]
        truth = truth[["batch_id", "category", "onset_h"]].assign(severity=np.nan)
        m = camp.measurements
        return camp, m[m["batch_id"].isin(camp.monitored_ids)], truth
    if name == "indpensim_contaminated":
        from .datasets.contaminate import build

        camp, data, truth = build()
        truth = truth[truth["severity"].isin([0.0, 1.0, 2.0])]  # normal, +20%, +40%
        test = data[data["batch_id"].isin(truth["batch_id"])]
        return camp, test, truth[["batch_id", "category", "onset_h", "severity"]]
    raise ValueError(f"unknown dataset {name}")


def score_subset(camp, test, truth, reference_ids, config: MonitorConfig) -> pd.DataFrame:
    """Fit on ``reference_ids`` and score the test batches: one row per test batch."""
    from .pipeline import resolve_config

    config = resolve_config(config, camp.kb)
    reference = fit_reference(
        camp.measurements,
        reference_ids,
        config,
        camp.kb.measured_control_loops,
        list(camp.kb.linked_signals),
    )
    result = diagnose(test, reference, config, kb=camp.kb)
    alerts = result.monitor_result.alerts
    table = result.table().set_index("batch_id") if result.reports else pd.DataFrame()
    rows = []
    for t in truth.itertuples(index=False):
        onset = t.onset_h if pd.notna(t.onset_h) else -np.inf
        mine = [a for a in alerts if a.batch_id == t.batch_id]
        after = [a.first_raised_h for a in mine if a.start_h >= onset]
        lead = table["leading_id"].get(t.batch_id, "") if len(table) else ""
        rows.append(
            {
                "batch_id": t.batch_id,
                "category": t.category,
                "severity": t.severity,
                "any_alert": bool(mine),
                "caught": bool(after),
                "onset_to_alert_h": (min(after) - t.onset_h)
                if after and pd.notna(t.onset_h)
                else np.nan,
                "contamination_leading": lead == "H01",
                "unscored_share": float(
                    result.monitor_result.scores.query("batch_id == @t.batch_id")[
                        "beyond_reference"
                    ].mean()
                )
                if len(result.monitor_result.scores)
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def evaluate(
    name: str,
    sizes=(5, 10, 20, 30),
    draws: int = 5,
    seed: int = 0,
    config: MonitorConfig = DEFAULT_CONFIG,
) -> pd.DataFrame:
    """One row per (reference size, draw, test batch)."""
    camp, test, truth = _dataset(name)
    pool = list(camp.reference_ids)
    rng = np.random.default_rng(seed)
    parts = []
    for n in sizes:
        if n > len(pool):
            continue
        k = 1 if n == len(pool) else draws
        for d in range(k):
            ids = sorted(rng.choice(pool, size=n, replace=False).tolist())
            df = score_subset(camp, test, truth, ids, config)
            parts.append(df.assign(n_reference=n, draw=d))
            print(f"  {name}: {n} reference batches, draw {d + 1}/{k} done", flush=True)
    return pd.concat(parts, ignore_index=True)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Pooled over draws: one row per reference size (and contaminant size)."""
    rows = []
    for n, g in df.groupby("n_reference"):
        normal = g[g["category"] == "normal"]
        row = {
            "reference batches": n,
            "draws": g["draw"].nunique(),
            "normal batches flagged": rate(int(normal["any_alert"].sum()), len(normal)),
            "contamination wrongly leading on normal": rate(
                int(normal["contamination_leading"].sum()), len(normal)
            ),
            "readings not scored (too few reference batches)": f"{100 * g['unscored_share'].mean():.1f}%",
        }
        for label, sel in _abnormal_groups(g):
            row[f"{label}: caught"] = rate(int(sel["caught"].sum()), len(sel))
            row[f"{label}: onset to alert"] = median_text(sel["onset_to_alert_h"])
            if (sel["category"] == "contamination").all():
                row[f"{label}: contamination leading"] = rate(
                    int(sel["contamination_leading"].sum()), len(sel)
                )
        rows.append(row)
    return pd.DataFrame(rows)


def _abnormal_groups(g: pd.DataFrame):
    for cat, label in (
        ("contamination", "contamination"),
        ("non_contamination_anomaly", "other faults"),
    ):
        sel = g[g["category"] == cat]
        if sel.empty:
            continue
        if sel["severity"].notna().any():
            for sev, s in sel.groupby("severity"):
                yield f"contaminant +{round(20 * sev)}%", s
        else:
            yield label, sel


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--datasets", nargs="+", default=["synthetic", "indpensim", "indpensim_contaminated"]
    )
    p.add_argument("--sizes", nargs="+", type=int, default=[5, 10, 20, 30])
    p.add_argument("--draws", type=int, default=5)
    p.add_argument("--quick", action="store_true", help="2 draws per size")
    p.add_argument("--align", default=None, help="compare by growth phase (MonitorConfig.align)")
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    config = DEFAULT_CONFIG if a.align is None else replace(DEFAULT_CONFIG, align=a.align)
    a.out.mkdir(parents=True, exist_ok=True)
    print(CAVEAT, "\n")
    for name in a.datasets:
        df = evaluate(name, a.sizes, 2 if a.quick else a.draws, config=config)
        df.to_csv(a.out / f"{name}_batches.csv", index=False)
        s = summarise(df)
        s.to_csv(a.out / f"{name}_summary.csv", index=False)
        print(f"\n== {name} ==")
        print(s.T.to_string(header=False), "\n", flush=True)


if __name__ == "__main__":
    main()
