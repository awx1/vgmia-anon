"""Public audit surface — document-level scoring + headline reporting.

This is the front-door module for the audit pipeline described in
§7.1 of the vgmia paper. It composes the building blocks
(:mod:`vgmia.calibrate`, :mod:`vgmia.aggregate`, :mod:`vgmia.metrics`)
into a small set of user-facing functions:

- :func:`score_document` --- aggregate a chunk-level signal vector into
  a document-level score under a chosen aggregator.
- :func:`headline_cell` --- score an entire (member, nonmember) split,
  returning AUC, bootstrap CI, and TPR at fixed FPR.
- :func:`AuditReport` --- the typed return value used by both
  ``headline_cell`` and the CLI.

All entry points here are pure-Python wrappers around already-tested
internals; see :doc:`api` for the per-function signature and
:doc:`audit_protocol` for the methodological contract this module
implements.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable, Mapping

import numpy as np

from vgmia import aggregate as _agg
from vgmia.calibrate import LRCalibrator
from vgmia.metrics import bootstrap_auc, tpr_at_fpr


# ---------------------------------------------------------------------------
# Aggregator registry — public.  Keep names stable across releases.
# ---------------------------------------------------------------------------

NON_LR_AGGREGATORS: dict[str, Callable[[np.ndarray], float]] = dict(_agg.NON_LR_AGGREGATORS)

ALL_AGGREGATOR_NAMES: tuple[str, ...] = (
    "mean",
    "trimmed_mean",
    "geometric_mean",
    "lr_test",
)


# ---------------------------------------------------------------------------
# Document-level scoring
# ---------------------------------------------------------------------------


def score_document(
    chunk_signals: np.ndarray,
    aggregator: str = "lr_test",
    calibrator: LRCalibrator | None = None,
) -> float:
    """Aggregate per-chunk signals to a single document-level score.

    Args:
        chunk_signals: 1-D array of per-chunk signal values (sign-corrected
            by the caller; see :mod:`vgmia.signals` for sign conventions).
        aggregator: One of :data:`ALL_AGGREGATOR_NAMES`.
        calibrator: Required when ``aggregator == "lr_test"``; ignored
            otherwise. Must be fit on a held-out calibration split.

    Returns:
        Scalar document score; higher is more member-like.

    Raises:
        ValueError: aggregator unknown, or ``lr_test`` requested without
            a fitted calibrator.
    """
    s = np.asarray(chunk_signals, dtype=np.float64).ravel()
    if aggregator == "lr_test":
        if calibrator is None:
            raise ValueError("aggregator='lr_test' requires a fitted calibrator")
        return float(np.sum(calibrator.per_chunk_log_lr(s)))
    if aggregator not in NON_LR_AGGREGATORS:
        raise ValueError(
            f"unknown aggregator {aggregator!r}; "
            f"choose from {ALL_AGGREGATOR_NAMES}"
        )
    return NON_LR_AGGREGATORS[aggregator](s)


# ---------------------------------------------------------------------------
# Headline cell — what the paper reports for the pre-registered AUC.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AuditReport:
    """Pre-registered headline cell summary.

    Numerical fields:
        auc, auc_ci_lo, auc_ci_hi: Doc-level AUC + bootstrap 95% CI.
        tpr_at_fpr_1, tpr_at_fpr_10: True-positive rate at fixed FPR.
        n_member, n_nonmember: Document counts on the eval split.

    Provenance fields:
        aggregator, signal, reference: Pre-registered cell identifiers.
        n_bootstrap: Bootstrap iteration count for the CI.

    Convertible to a dict via :meth:`to_dict` for JSON-serialization.
    """

    auc: float
    auc_ci_lo: float
    auc_ci_hi: float
    tpr_at_fpr_1: float
    tpr_at_fpr_10: float
    n_member: int
    n_nonmember: int
    aggregator: str
    signal: str
    reference: str
    n_bootstrap: int

    def to_dict(self) -> dict:
        return asdict(self)


def headline_cell(
    member_doc_signals: Mapping[str, np.ndarray],
    nonmember_doc_signals: Mapping[str, np.ndarray],
    *,
    aggregator: str = "lr_test",
    calibrator: LRCalibrator | None = None,
    signal: str = "min_k_pct_plus_20",
    reference: str = "vg_minus_llama3",
    n_bootstrap: int = 10_000,
    seed: int = 1337,
) -> AuditReport:
    """Score a pre-registered headline cell end-to-end.

    Args:
        member_doc_signals: ``{doc_id -> chunk_signal_vector}`` for the
            member side of the eval split.
        nonmember_doc_signals: same for the non-member side.
        aggregator, signal, reference: Pre-registered cell identifiers
            (recorded in the report; ``signal`` and ``reference`` are
            metadata only --- the chunk arrays must already be the
            correct signal/reference variant).
        calibrator: Required when ``aggregator == "lr_test"``.
        n_bootstrap: Bootstrap iteration count for AUC CI.
        seed: RNG seed for the bootstrap.

    Returns:
        :class:`AuditReport`.
    """
    m = np.array(
        [
            score_document(v, aggregator=aggregator, calibrator=calibrator)
            for v in member_doc_signals.values()
        ],
        dtype=np.float64,
    )
    nm = np.array(
        [
            score_document(v, aggregator=aggregator, calibrator=calibrator)
            for v in nonmember_doc_signals.values()
        ],
        dtype=np.float64,
    )
    y = np.concatenate([np.ones(m.size, dtype=np.int8), np.zeros(nm.size, dtype=np.int8)])
    s = np.concatenate([m, nm])

    boot = bootstrap_auc(y, s, n_boot=n_bootstrap, seed=seed)
    return AuditReport(
        auc=float(boot["auc"]),
        auc_ci_lo=float(boot["ci_lo"]),
        auc_ci_hi=float(boot["ci_hi"]),
        tpr_at_fpr_1=float(tpr_at_fpr(y, s, target_fpr=0.01)),
        tpr_at_fpr_10=float(tpr_at_fpr(y, s, target_fpr=0.10)),
        n_member=int(m.size),
        n_nonmember=int(nm.size),
        aggregator=aggregator,
        signal=signal,
        reference=reference,
        n_bootstrap=int(n_bootstrap),
    )


__all__ = [
    "AuditReport",
    "ALL_AGGREGATOR_NAMES",
    "NON_LR_AGGREGATORS",
    "headline_cell",
    "score_document",
]
