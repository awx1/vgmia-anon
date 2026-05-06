"""vgmia --- document-level membership inference audit framework.

The five user-facing modules documented in §7.1 of the paper:

- :mod:`vgmia.corpus`     --- corpus build (date-cutoff splits, dedup,
  per-domain rebalance).
- :mod:`vgmia.signals`    --- per-chunk signal extraction
  (NLL, Min-K%, Min-K%++, zlib).
- :mod:`vgmia.audit`      --- document-level scoring + headline reporting.
- :mod:`vgmia.bounds`     --- group-DP bound + critical-eps sensitivity.
- :mod:`vgmia.calibrate`  --- KDE LR-test calibrator.

Quick reference:
    >>> from vgmia.audit import headline_cell, AuditReport
    >>> from vgmia.calibrate import LRCalibrator
    >>> from vgmia.bounds import linear_mu_group_auc_bound

See ``docs/quickstart.md`` for an end-to-end walkthrough and
``docs/audit_protocol.md`` for the methodological contract.
"""

from vgmia import audit, bounds, calibrate, corpus, signals

__version__ = "0.1.1"

__all__ = [
    "__version__",
    "audit",
    "bounds",
    "calibrate",
    "corpus",
    "signals",
]
