"""Layer 3a, reference memory: what a normal batch looks like.

Statistical process monitoring has two phases (NIST):

* Phase I builds the reference from batches the scientists approve as normal.
  :func:`build_reference` takes an explicit list of approved batch IDs and never
  sees the outcomes table.
* Phase II monitors new batches against that reference, which stays *frozen*. A
  :class:`ReferenceProfile` carries a version hash and the list of batches it was
  built from, and is only replaced through a new, documented build. It is never
  updated automatically.

For each variable and each elapsed hour, the reference stores the median and a
robust scale (1.4826 x MAD, which matches the standard deviation for normal data).
Values within +/- ``window_h`` hours are pooled to steady the estimates when there
are few batches. When MAD is 0, the scale falls back to the variable's ``min_scale``
instead of dividing by zero.

Growth-phase alignment (optional, off by default). Prototype runs start growing at
different times, so comparing hour 20 with hour 20 can make a slow start look abnormal.
With ``align`` set to a marker signal (one that changes clearly once growth starts,
e.g. dissolved oxygen falling or oxygen uptake rising), each batch's *phase marker* is
the first time that signal has moved ``fraction`` of the way from its starting level to
its extreme in the approved batches (two readings in a row). From the moment the marker
is seen, the batch is compared with the reference at the same growth stage: its hours
are shifted by (its marker time - the approved batches' median marker time), at most
``max_shift_h``. Before the marker is seen, the batch is compared with the end of the
normal lag phase, up to the latest plausible marker time, and with clock time after
that (so a batch that never starts growing still alerts). Only results available
at each moment are used, so monitoring and replay stay causal, and alerts keep real
elapsed hours.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from .ingest import valid_values
from .schema import VARIABLES

MAD_TO_SIGMA = 1.4826  # 1 / 0.6745

STATS_COLUMNS = ["variable", "hour", "median", "scale", "mad", "n_values", "n_batches"]


@dataclass(frozen=True)
class ReferenceProfile:
    stats: pd.DataFrame
    batch_ids: tuple[str, ...]
    params: dict
    thresholds: dict[str, dict[str, float]] = field(default_factory=dict)
    calibration: dict = field(default_factory=dict)
    created_at: str = ""
    version: str = ""

    @property
    def alignment(self) -> dict | None:
        """Growth-phase alignment settings, or None when batches are compared by clock time."""
        return self.params.get("alignment")

    def lookup(self, variable: pd.Series, elapsed_h: pd.Series) -> pd.DataFrame:
        """Reference median/scale/support for each (variable, reference hour) pair. With
        alignment, pass the aligned hours from :func:`reference_hours`."""
        keys = pd.DataFrame(
            {"variable": variable.to_numpy(), "hour": np.rint(elapsed_h.to_numpy())}
        )
        merged = keys.merge(self.stats, on=["variable", "hour"], how="left")
        return merged[["median", "scale", "n_batches"]].set_axis(variable.index)

    def with_thresholds(self, thresholds: dict, calibration: dict) -> ReferenceProfile:
        frozen = replace(
            self,
            thresholds=thresholds,
            calibration=calibration,
            created_at=datetime.now(UTC).isoformat(timespec="seconds"),
        )
        return replace(frozen, version=_version(frozen))

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "created_at": self.created_at,
            "batch_ids": list(self.batch_ids),
            "params": self.params,
            "thresholds": self.thresholds,
            "calibration": self.calibration,
            "stats": self.stats.to_dict(orient="records"),
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> ReferenceProfile:
        d = json.loads(Path(path).read_text())
        profile = cls(
            stats=pd.DataFrame(d["stats"], columns=STATS_COLUMNS),
            batch_ids=tuple(d["batch_ids"]),
            params=d["params"],
            thresholds=d["thresholds"],
            calibration=d["calibration"],
            created_at=d["created_at"],
            version=d["version"],
        )
        if _version(profile) != profile.version:
            raise ValueError("Reference profile contents do not match its version hash")
        return profile


def _version(profile: ReferenceProfile) -> str:
    payload = json.dumps(
        {
            "batch_ids": sorted(profile.batch_ids),
            "params": profile.params,
            "thresholds": profile.thresholds,
            "stats": profile.stats.round(6).to_dict(orient="records"),
        },
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


MARKER_FRACTION = 0.2  # share of the way from starting level to extreme
MAX_SHIFT_H = 12.0


def marker_spec(
    data: pd.DataFrame, variable: str, fraction: float = MARKER_FRACTION
) -> dict | None:
    """Marker threshold from the approved batches' median clock-time trajectory."""
    g = data[data["variable"] == variable]
    if g.empty:
        return None
    med = g.groupby(np.rint(g["elapsed_h"]))["value"].median().sort_index()
    if len(med) < 6:
        return None
    start = float(med.iloc[:3].median())
    hi, lo = float(med.max()), float(med.min())
    rising = (hi - start) >= (start - lo)
    extreme = hi if rising else lo
    if extreme == start:
        return None
    # End of the normal lag: the last hour, before the extreme, at which the median is
    # still within 5% of the way from start to extreme.
    moved = (med - start) / (extreme - start)
    before = moved.loc[: moved.idxmax()]
    still = before[before <= 0.05]
    return {
        "variable": variable,
        "threshold": round(start + fraction * (extreme - start), 6),
        "rising": bool(rising),
        "fraction": fraction,
        "lag_end_h": float(still.index.max()) if len(still) else float(med.index.min()),
    }


def marker_times(measurements: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Per batch: when the marker was crossed (``marker_h``, measurement time) and when
    that was known (``marker_known_h``, availability of the confirming second reading)."""
    m = valid_values(measurements)
    m = m[m["variable"] == spec["variable"]].sort_values(["batch_id", "elapsed_h"])
    rows = []
    for b, g in m.groupby("batch_id", sort=False):
        v = g["value"].to_numpy()
        crossed = v >= spec["threshold"] if spec["rising"] else v <= spec["threshold"]
        both = crossed[:-1] & crossed[1:]
        if both.any():
            i = int(np.argmax(both))
            rows.append([b, float(g["elapsed_h"].iloc[i]), float(g["available_h"].iloc[i + 1])])
    return pd.DataFrame(rows, columns=["batch_id", "marker_h", "marker_known_h"])


def phase_shifts(
    measurements: pd.DataFrame, alignment: dict | None, causal: bool = True
) -> np.ndarray:
    """Hours each row is shifted by: reference hour = elapsed hour - shift.

    Causal (monitoring): once a batch's marker is known, its marker shift. Before that,
    the batch is held at the end of the normal lag (it has not started growing yet), but
    only until the latest plausible marker time; after that clock time applies again, so
    a batch that never starts growing still stands out. Non-causal (building the
    reference from finished approved batches): every row gets its batch's marker shift."""
    shift = np.zeros(len(measurements))
    if not alignment or measurements.empty:
        return shift
    mk = marker_times(measurements, alignment).set_index("batch_id")
    elapsed = measurements["elapsed_h"].to_numpy(dtype=float)
    b = measurements["batch_id"]
    per_batch = (mk["marker_h"] - alignment["reference_marker_h"]).clip(
        -alignment["max_shift_h"], alignment["max_shift_h"]
    )
    s = b.map(per_batch).to_numpy(dtype=float)
    if not causal:
        return np.where(np.isfinite(s), s, 0.0)
    known = b.map(mk["marker_known_h"]).to_numpy(dtype=float)
    seen = np.isfinite(known) & (measurements["available_h"].to_numpy(dtype=float) >= known)
    shift[seen] = s[seen]
    lag_end = alignment.get("lag_end_h")
    if lag_end is not None:
        latest = alignment["reference_marker_h"] + alignment["max_shift_h"]
        hold = ~seen & (elapsed > lag_end) & (elapsed <= latest)
        shift[hold] = elapsed[hold] - lag_end
    return shift


def reference_hours(measurements: pd.DataFrame, reference: ReferenceProfile) -> np.ndarray:
    """The hour at which to look each row up in the reference: elapsed hours, or
    elapsed hours minus the batch's phase shift once its marker is known."""
    return measurements["elapsed_h"].to_numpy(dtype=float) - phase_shifts(
        measurements, reference.alignment
    )


def batch_phase_shift(scores: pd.DataFrame, batch_id: str) -> float:
    """The growth-phase shift applied to a batch at its latest reading (0 when batches
    are compared by clock time). Charts shift the reference band by this much."""
    if "phase_shift_h" not in scores:
        return 0.0
    s = scores[scores["batch_id"] == batch_id]
    if s.empty:
        return 0.0
    v = s.sort_values("elapsed_h")["phase_shift_h"].iloc[-1]
    return float(v) if pd.notna(v) else 0.0


def build_reference(
    measurements: pd.DataFrame,
    batch_ids,
    window_h: float = 1.0,
    control_loops: dict | None = None,
    linked: dict | None = None,
    align: str | None = None,
) -> ReferenceProfile:
    """Phase I: estimate robust per-hour reference statistics from approved batches.
    ``align`` names the marker signal for growth-phase alignment (None: clock time)."""
    batch_ids = tuple(sorted(set(batch_ids)))
    unknown = set(batch_ids) - set(measurements["batch_id"])
    if unknown:
        raise ValueError(f"Approved batches not found in measurements: {sorted(unknown)}")
    data = valid_values(measurements[measurements["batch_id"].isin(batch_ids)])
    data = data[data["variable"].isin(VARIABLES.keys())]

    alignment = None
    if align:
        spec = marker_spec(data, align)
        mk = marker_times(data, spec) if spec else pd.DataFrame()
        if spec and len(mk):
            alignment = {
                **spec,
                "reference_marker_h": float(np.median(mk["marker_h"])),
                "max_shift_h": MAX_SHIFT_H,
            }
            data = data.assign(
                elapsed_h=data["elapsed_h"].to_numpy(dtype=float)
                - phase_shifts(data, alignment, causal=False)
            )

    rows = []
    for variable, group in data.groupby("variable"):
        elapsed = group["elapsed_h"].to_numpy()
        values = group["value"].to_numpy()
        batches = group["batch_id"].to_numpy()
        for hour in np.unique(np.rint(elapsed)):
            sel = np.abs(elapsed - hour) <= window_h
            v = values[sel]
            med = float(np.median(v))
            mad = float(np.median(np.abs(v - med)))
            scale = max(MAD_TO_SIGMA * mad, VARIABLES[variable].min_scale)
            rows.append(
                [variable, float(hour), med, scale, mad, int(sel.sum()), len(set(batches[sel]))]
            )

    stats = pd.DataFrame(rows, columns=STATS_COLUMNS)
    params: dict = {"window_h": window_h}
    if alignment:
        params["alignment"] = alignment
    if control_loops:
        # {controlled variable: [controller output variable, output raises the variable]}
        params["control_loops"] = {c: [e, bool(r)] for c, (e, r) in sorted(control_loops.items())}
    if linked:
        # {"signals": [...], "scales": {signal: normal spread of its smoothed change}}
        params["linked_shift"] = linked
    return ReferenceProfile(stats=stats, batch_ids=batch_ids, params=params)
