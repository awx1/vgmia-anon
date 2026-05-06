"""KDE-based likelihood-ratio calibration for the LR-test aggregator (P3).

Per-chunk log-LR uses Gaussian KDEs fit on the calibration split. Doc-level
score is the sum of clipped per-chunk log-LRs. Clipping prevents a single
outlier chunk from dominating a multi-thousand-chunk doc score.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import gaussian_kde


class LRCalibrator:
    """Fit two 1-D KDEs (members vs nonmembers) and emit per-chunk log-LRs.

    The LR sign is correct by construction: log p(s|member) - log p(s|nonmember)
    is positive when the input looks more member-like, regardless of the
    underlying signal's sign convention.
    """

    def __init__(
        self,
        member: np.ndarray,
        nonmember: np.ndarray,
        clip: float = 50.0,
    ):
        member = np.asarray(member, dtype=np.float64)
        nonmember = np.asarray(nonmember, dtype=np.float64)
        # gaussian_kde fails on a degenerate (zero-variance) sample; raise
        # so the caller can decide to skip this (signal, reference) cell.
        if member.size < 2 or nonmember.size < 2:
            raise ValueError("KDE needs >= 2 points per class")
        if float(member.std(ddof=1)) < 1e-10 or float(nonmember.std(ddof=1)) < 1e-10:
            raise ValueError("constant calibration distribution; cannot fit KDE")
        self.kde_m = gaussian_kde(member)  # Scott's rule
        self.kde_nm = gaussian_kde(nonmember)
        self.clip = float(clip)
        self.bw_m = float(self.kde_m.factor)
        self.bw_nm = float(self.kde_nm.factor)
        self.n_m = int(member.size)
        self.n_nm = int(nonmember.size)
        self._range = (
            float(min(member.min(), nonmember.min())),
            float(max(member.max(), nonmember.max())),
        )

    def per_chunk_log_lr(self, signals) -> np.ndarray:
        signals = np.atleast_1d(np.asarray(signals, dtype=np.float64))
        log_p_m = self.kde_m.logpdf(signals)
        log_p_nm = self.kde_nm.logpdf(signals)
        return np.clip(log_p_m - log_p_nm, -self.clip, self.clip)

    def doc_score(self, chunk_signals) -> float:
        """Document score = sum of (clipped) per-chunk log-LRs."""
        return float(self.per_chunk_log_lr(chunk_signals).sum())

    def density_integrals(self, n_grid: int = 1024) -> dict:
        """Trapezoidal integral of each fitted KDE over a wide range. Both
        should be ~1.0; large deviations indicate the density has mass
        outside the grid (caller widens) or a fit pathology."""
        lo, hi = self._range
        span = max(hi - lo, 1e-6)
        x = np.linspace(lo - 5 * span, hi + 5 * span, n_grid)
        return {
            "member_integral": float(np.trapezoid(self.kde_m.pdf(x), x)),
            "nonmember_integral": float(np.trapezoid(self.kde_nm.pdf(x), x)),
        }
