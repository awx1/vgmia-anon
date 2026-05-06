"""Sanity tests for P3 scoring (metrics, aggregators, KDE LR, splits).

These run on synthetic data — no models, no GPU.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vgmia.aggregate import (
    NON_LR_AGGREGATORS,
    agg_geometric_mean,
    agg_mean,
    agg_min,
    agg_trimmed_mean,
)
from vgmia.calibrate import LRCalibrator
from vgmia.metrics import auc, bootstrap_auc, log_auc, tpr_at_fpr


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def test_random_auc_is_half():
    """Random scores should have AUC ≈ 0.5 ± 0.02 with N=4000 samples."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=4000)
    s = rng.standard_normal(4000)
    val = auc(y, s)
    assert 0.48 <= val <= 0.52, f"random AUC = {val} outside [0.48, 0.52]"


def test_separable_auc_is_one():
    y = np.array([0] * 50 + [1] * 50)
    s = np.concatenate([np.zeros(50), np.ones(50) * 5])
    assert auc(y, s) == pytest.approx(1.0)


def test_tpr_at_fpr_is_finite_and_bounded():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=200)
    s = rng.standard_normal(200) + 0.4 * y
    for f in (0.01, 0.10, 0.25):
        v = tpr_at_fpr(y, s, f)
        assert 0.0 <= v <= 1.0
        assert np.isfinite(v)


def test_log_auc_random_is_below_separable():
    """Log-AUC weights low-FPR heavily, so a random classifier scores
    much lower than a separable one (random ~0.14 in the [1e-3, 1] window).
    """
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, size=2000)
    s = rng.standard_normal(2000)
    v_random = log_auc(y, s)
    y2 = np.array([0] * 200 + [1] * 200)
    s2 = np.concatenate([np.zeros(200), np.ones(200) * 5])
    v_perfect = log_auc(y2, s2)
    assert 0.0 <= v_random <= 0.3, f"random log-AUC = {v_random} unreasonable"
    assert v_perfect > 0.9, f"separable log-AUC = {v_perfect} should be ~1"


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, size=400)
    s = rng.standard_normal(400) + 0.6 * y
    boot = bootstrap_auc(y, s, n_boot=500, seed=7)
    assert boot["ci_lo"] <= boot["auc"] <= boot["ci_hi"]
    assert boot["n_valid_boot"] > 400


# ---------------------------------------------------------------------------
# Aggregators
# ---------------------------------------------------------------------------


def test_aggregators_basic():
    s = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert agg_mean(s) == pytest.approx(3.0)
    assert agg_min(s) == pytest.approx(1.0)
    assert agg_geometric_mean(s) == pytest.approx(np.exp(np.mean(np.log(s))))


def test_geometric_mean_nan_for_nonpositive():
    s = np.array([1.0, -2.0, 3.0])
    assert np.isnan(agg_geometric_mean(s))
    s2 = np.array([0.0, 1.0])
    assert np.isnan(agg_geometric_mean(s2))


def test_trimmed_mean_drops_extremes():
    s = np.concatenate([[-100.0], np.ones(8), [100.0]])  # 10 elements
    # frac=0.10 → trim 1 from each end → mean of 8 ones = 1.0
    assert agg_trimmed_mean(s, frac=0.10) == pytest.approx(1.0)


def test_non_lr_dispatch_keys():
    assert set(NON_LR_AGGREGATORS) == {"mean", "min", "geometric_mean", "trimmed_mean"}


# ---------------------------------------------------------------------------
# Calibrator (LR test)
# ---------------------------------------------------------------------------


def test_lr_calibrator_density_integrals_close_to_one():
    rng = np.random.default_rng(11)
    m = rng.normal(loc=0.5, scale=1.0, size=400)
    nm = rng.normal(loc=-0.5, scale=1.0, size=400)
    cal = LRCalibrator(m, nm)
    integ = cal.density_integrals()
    assert 0.95 <= integ["member_integral"] <= 1.05
    assert 0.95 <= integ["nonmember_integral"] <= 1.05


def test_lr_sign_is_correct():
    """For inputs drawn from the member distribution, mean log-LR > 0."""
    rng = np.random.default_rng(12)
    m = rng.normal(loc=2.0, scale=1.0, size=500)
    nm = rng.normal(loc=-2.0, scale=1.0, size=500)
    cal = LRCalibrator(m, nm)
    test_member = rng.normal(loc=2.0, scale=1.0, size=200)
    test_nonmember = rng.normal(loc=-2.0, scale=1.0, size=200)
    assert cal.per_chunk_log_lr(test_member).mean() > 0
    assert cal.per_chunk_log_lr(test_nonmember).mean() < 0


def test_lr_clip_bounds():
    rng = np.random.default_rng(13)
    m = rng.normal(loc=0.0, scale=1.0, size=300)
    nm = rng.normal(loc=10.0, scale=0.1, size=300)
    cal = LRCalibrator(m, nm, clip=5.0)
    out = cal.per_chunk_log_lr(np.array([-1000.0, 1000.0, 0.0]))
    assert out.min() >= -5.0 - 1e-9
    assert out.max() <= +5.0 + 1e-9


# ---------------------------------------------------------------------------
# Doc-id split disjointness — local re-implementation matching p3_score.make_eval_split
# ---------------------------------------------------------------------------


def test_make_eval_split_disjoint():
    from scripts.p3_score import make_eval_split  # type: ignore

    rng = np.random.default_rng(0)
    rows = []
    for src in ["arxiv", "github"]:
        for is_m in [True, False]:
            for i in range(40):
                rows.append({"doc_id": f"{src}-{is_m}-{i}", "source": src,
                             "is_member": is_m})
    docs = pd.DataFrame(rows)
    split = make_eval_split(docs, calibration_frac=0.30, seed=1337)
    calib = set(split.loc[split["eval_split"] == "calibration", "doc_id"])
    eval_ = set(split.loc[split["eval_split"] == "eval", "doc_id"])
    assert calib.isdisjoint(eval_)
    # ratios within 5pp
    assert abs(len(calib) / (len(calib) + len(eval_)) - 0.30) < 0.05
