"""Smoke tests for the vgmia.audit public API.

These tests pin the user-facing surface promised by docs/api.md and
docs/audit_protocol.md. Breaking any of them is a SemVer break.
"""
from __future__ import annotations

import numpy as np
import pytest

from vgmia.audit import (
    ALL_AGGREGATOR_NAMES,
    NON_LR_AGGREGATORS,
    AuditReport,
    headline_cell,
    score_document,
)
from vgmia.bounds import SIGMA_VG, linear_mu_group_auc_bound
from vgmia.calibrate import LRCalibrator


def test_aggregator_names_stable():
    assert ALL_AGGREGATOR_NAMES == ("mean", "trimmed_mean", "geometric_mean", "lr_test")


def test_non_lr_aggregator_registry():
    for name in ("mean", "trimmed_mean", "geometric_mean"):
        assert name in NON_LR_AGGREGATORS
        out = NON_LR_AGGREGATORS[name](np.array([0.1, 0.2, 0.3]))
        assert isinstance(out, float)


def test_score_document_mean():
    s = np.array([0.1, 0.2, 0.3, 0.4])
    assert score_document(s, aggregator="mean") == pytest.approx(0.25)


def test_score_document_lr_requires_calibrator():
    with pytest.raises(ValueError, match="lr_test"):
        score_document(np.array([0.1, 0.2]), aggregator="lr_test", calibrator=None)


def test_score_document_unknown_aggregator():
    with pytest.raises(ValueError, match="unknown aggregator"):
        score_document(np.array([0.1, 0.2]), aggregator="not_a_real_one")


def test_headline_cell_returns_audit_report():
    rng = np.random.default_rng(0)
    m = {f"m{i}": rng.normal(0.1, 1.0, size=10) for i in range(20)}
    nm = {f"nm{i}": rng.normal(0.0, 1.0, size=10) for i in range(20)}
    report = headline_cell(
        m, nm,
        aggregator="mean", n_bootstrap=500,
        signal="test_signal", reference="test_ref",
    )
    assert isinstance(report, AuditReport)
    assert 0.0 <= report.auc <= 1.0
    assert report.auc_ci_lo <= report.auc <= report.auc_ci_hi
    assert report.n_member == 20 and report.n_nonmember == 20
    assert report.signal == "test_signal" and report.reference == "test_ref"
    assert report.aggregator == "mean" and report.n_bootstrap == 500


def test_headline_cell_lr_test():
    rng = np.random.default_rng(0)
    cal_m  = rng.normal(0.5, 1.0, size=200)
    cal_nm = rng.normal(0.0, 1.0, size=200)
    cal = LRCalibrator(member=cal_m, nonmember=cal_nm)
    m  = {f"m{i}":  rng.normal(0.5, 1.0, size=12) for i in range(15)}
    nm = {f"nm{i}": rng.normal(0.0, 1.0, size=12) for i in range(15)}
    r = headline_cell(m, nm, aggregator="lr_test", calibrator=cal,
                      signal="t", reference="t", n_bootstrap=500)
    assert r.auc > 0.5  # mild member-side offset → AUC above chance


def test_audit_report_to_dict_keys():
    rng = np.random.default_rng(1)
    r = headline_cell(
        {"m0": rng.normal(0, 1, size=4)}, {"nm0": rng.normal(0, 1, size=4)},
        aggregator="mean", n_bootstrap=100, signal="s", reference="r",
    )
    d = r.to_dict()
    assert set(d.keys()) == {
        "auc", "auc_ci_lo", "auc_ci_hi",
        "tpr_at_fpr_1", "tpr_at_fpr_10",
        "n_member", "n_nonmember",
        "aggregator", "signal", "reference", "n_bootstrap",
    }


def test_bounds_pinned_constant_and_curve():
    assert SIGMA_VG == pytest.approx(0.6143481)
    eps_seq, mu, auc_bound = linear_mu_group_auc_bound(sigma=SIGMA_VG, k=20)
    assert 1.8 < eps_seq < 2.0
    assert 0.99 < auc_bound <= 1.0


def test_top_level_imports():
    import vgmia
    assert vgmia.__version__ == "0.1.1"
    # The five user-facing modules promised by docs/api.md.
    for sub in ("corpus", "signals", "audit", "bounds", "calibrate"):
        assert hasattr(vgmia, sub), f"vgmia.{sub} missing from public API"
