"""Document-level aggregators for chunk-level signals (P3).

Each non-LR aggregator takes a 1-D array of chunk-level values (already
ref-subtracted by the caller, NOT sign-flipped) and returns a scalar.
The membership-direction sign factor is applied OUTSIDE this module —
see SIGNAL_DIRECTION in scripts/p3_score.py — so aggregators stay pure
numerical reductions.

The LR-test aggregator lives in calibrate.LRCalibrator because it needs
fitted KDE state. Its output is intrinsically signed (higher → more
member-like), so no sign factor is applied to LR scores.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def agg_mean(s: np.ndarray) -> float:
    return float(np.mean(s))


def agg_min(s: np.ndarray) -> float:
    return float(np.min(s))


def agg_geometric_mean(s: np.ndarray) -> float:
    """Defined only for strictly-positive inputs; returns NaN otherwise.

    Several signals (min_k_pct_plus_20, ref-subtracted variants) take
    non-positive values, so this aggregator's cell is N/A there. Keeps
    the output schema rectangular without inventing a shifted variant.
    """
    s = np.asarray(s, dtype=np.float64)
    if s.size == 0 or np.any(s <= 0):
        return float("nan")
    return float(np.exp(np.mean(np.log(s))))


def agg_trimmed_mean(s: np.ndarray, frac: float = 0.10) -> float:
    """Drop top and bottom `frac` of values then average. Falls back to
    the median when the trim would consume the whole vector."""
    s = np.sort(np.asarray(s, dtype=np.float64))
    n = s.size
    if n == 0:
        return float("nan")
    k = int(np.floor(frac * n))
    if 2 * k >= n:
        return float(np.median(s))
    return float(np.mean(s[k : n - k]))


NON_LR_AGGREGATORS: dict[str, Callable[[np.ndarray], float]] = {
    "mean": agg_mean,
    "min": agg_min,
    "geometric_mean": agg_geometric_mean,
    "trimmed_mean": agg_trimmed_mean,
}
