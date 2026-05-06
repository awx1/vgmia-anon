"""AUC, TPR-at-FPR, log-AUC, and bootstrap helpers for P3.

Bootstrap resampling unit is chosen by the caller — feed doc-level
(y, score) pairs for doc-level CIs, chunk-level pairs for chunk-level
CIs. The chunk-vs-doc paired bootstrap uses doc_id resampling.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, roc_curve


def _fast_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Rank-based AUC, ~5-10x faster than sklearn for small N because it
    skips sklearn's input validation and curve construction. Used inside
    bootstrap loops where the inner AUC is the bottleneck."""
    n = y_true.size
    if n == 0:
        return float("nan")
    n_pos = int(y_true.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(scores, method="average")
    pos_rank_sum = float(ranks[y_true == 1].sum())
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def auc(y_true, scores) -> float:
    y_true = np.asarray(y_true, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    if np.unique(y_true).size < 2:
        return float("nan")
    return float(roc_auc_score(y_true, scores))


def tpr_at_fpr(y_true, scores, target_fpr: float) -> float:
    y_true = np.asarray(y_true, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    if np.unique(y_true).size < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(np.interp(target_fpr, fpr, tpr))


def log_auc(
    y_true,
    scores,
    fpr_lo: float = 1e-3,
    fpr_hi: float = 1.0,
    n_grid: int = 1024,
) -> float:
    """Carlini et al. 2022 low-FPR log-AUC variant.

    Integrates TPR against log10(FPR) on a uniform log-grid in
    [fpr_lo, fpr_hi] and normalizes by the log-x range. Result is in
    [0, 1] like a regular AUC; 0.5 corresponds to random.
    """
    y_true = np.asarray(y_true, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    if np.unique(y_true).size < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, scores)
    grid = np.geomspace(fpr_lo, fpr_hi, n_grid)
    tpr_grid = np.interp(grid, fpr, tpr)
    log_grid = np.log10(grid)
    return float(np.trapezoid(tpr_grid, log_grid) / (log_grid[-1] - log_grid[0]))


def bootstrap_auc(
    y_true,
    scores,
    n_boot: int = 10_000,
    seed: int = 1337,
) -> dict:
    """Single-axis bootstrap of AUC. The resampling level (chunks vs docs)
    is implicit in what (y, scores) the caller passes."""
    y_true = np.asarray(y_true, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)
    n = y_true.size
    rng = np.random.default_rng(seed)
    aucs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        ys = y_true[idx]
        ss = scores[idx]
        aucs[b] = _fast_auc(ys, ss)
    valid = aucs[~np.isnan(aucs)]
    point = auc(y_true, scores)
    if valid.size == 0:
        return {"auc": point, "ci_lo": float("nan"), "ci_hi": float("nan"),
                "boot_std": float("nan"), "n_valid_boot": 0}
    lo, hi = np.percentile(valid, [2.5, 97.5])
    return {
        "auc": float(point),
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "boot_std": float(valid.std(ddof=1)),
        "n_valid_boot": int(valid.size),
    }


def bootstrap_paired_doc_chunk(
    doc_ids: list,
    doc_y: dict,
    doc_score: dict,
    chunk_y_by_doc: dict,
    chunk_score_by_doc: dict,
    n_boot: int = 10_000,
    seed: int = 1337,
) -> dict:
    """Paired doc-level bootstrap for chunk-vs-doc AUC delta.

    Resamples doc_ids with replacement; for each resample computes both
    the doc-level AUC (using doc-aggregated scores) and the chunk-level
    AUC (concatenating chunks of the resampled docs). Delta CI is the
    percentile interval of (doc_auc - chunk_auc).
    """
    rng = np.random.default_rng(seed)
    n = len(doc_ids)
    doc_ids = list(doc_ids)
    # Pre-extract arrays for speed.
    dy_arr = np.array([doc_y[d] for d in doc_ids], dtype=np.int8)
    ds_arr = np.array([doc_score[d] for d in doc_ids], dtype=np.float64)
    cy_lists = [chunk_y_by_doc[d] for d in doc_ids]
    cs_lists = [chunk_score_by_doc[d] for d in doc_ids]

    doc_aucs = np.empty(n_boot)
    chunk_aucs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        dy = dy_arr[idx]
        ds = ds_arr[idx]
        cy = np.concatenate([cy_lists[i] for i in idx])
        cs = np.concatenate([cs_lists[i] for i in idx])
        doc_aucs[b] = _fast_auc(dy, ds)
        chunk_aucs[b] = _fast_auc(cy.astype(np.int8), cs.astype(np.float64))

    deltas = doc_aucs - chunk_aucs
    valid = ~np.isnan(deltas)
    return {
        "doc_ci": (
            float(np.nanpercentile(doc_aucs, 2.5)),
            float(np.nanpercentile(doc_aucs, 97.5)),
        ),
        "chunk_ci": (
            float(np.nanpercentile(chunk_aucs, 2.5)),
            float(np.nanpercentile(chunk_aucs, 97.5)),
        ),
        "delta_ci": (
            float(np.nanpercentile(deltas, 2.5)),
            float(np.nanpercentile(deltas, 97.5)),
        ),
        "delta_boot_std": float(np.nanstd(deltas, ddof=1)),
        "n_valid_boot": int(valid.sum()),
    }
