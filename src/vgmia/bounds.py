"""Group-DP bound on membership-inference AUC for DP-SGD-trained models.

Lifts the pure functions out of scripts/d1_bound.py so P3.5's sensitivity
sweep can call them without re-implementing accountants. The bound is the
"linear-mu" variant: derive per-sequence mu from (eps_seq, delta) via the
f-DP characterization, scale by k for group privacy, then map mu_k → AUC
via Gaussian-DP (Mahloujifar 2022). This is the headline column in
artifacts/option1/bound_curve.parquet (auc_bound).

Numerical conventions
---------------------
* All eps quantities are pure (eps, delta) DP at delta = 1.1e-10 unless
  otherwise specified.
* mu values are dimensionless f-DP curve parameters.
* auc_bound is in [0.5, 1.0] — 0.5 corresponds to no privacy loss, 1.0 to
  perfect attack feasibility.
"""
from __future__ import annotations

import numpy as np
import scipy.stats as st
from dp_accounting import dp_event
from dp_accounting.pld import pld_privacy_accountant
from scipy.optimize import brentq

# VaultGemma published parameters — pinned here so callers don't have to
# re-derive them. See scripts/d1_bound.py for the citation trail.
SIGMA_VG: float = 0.6143481
ITERATIONS: int = 100_000
BATCH_SIZE: int = 506
BASE_DATASET_TOKENS: float = 13e12
MAX_DOC_REPETITION: int = 7
SEQ_LEN: int = 1024
TOTAL_SEQUENCES: float = MAX_DOC_REPETITION * BASE_DATASET_TOKENS / SEQ_LEN
TARGET_DELTA: float = 1.1e-10
SAMPLING_RATE: float = BATCH_SIZE / TOTAL_SEQUENCES


# ---------------------------------------------------------------------------
# Per-sequence eps from sigma
# ---------------------------------------------------------------------------


def per_sequence_eps_via_truncated(
    sigma: float,
    n: int = int(TOTAL_SEQUENCES),
    batch: int = BATCH_SIZE,
    t: int = ITERATIONS,
    target_delta: float = TARGET_DELTA,
) -> float:
    """Per-sequence eps under truncated-Poisson Gaussian (VaultGemma §5.3)."""
    event = dp_event.TruncatedSubsampledGaussianDpEvent(
        dataset_size=n,
        sampling_probability=batch / n,
        truncated_batch_size=batch,
        noise_multiplier=sigma,
    )
    acct = pld_privacy_accountant.PLDAccountant()
    acct.compose(event, t)
    return float(acct.get_epsilon(target_delta))


# ---------------------------------------------------------------------------
# (eps, delta) → mu (smallest mu-GDP that implies (eps, delta)-DP)
# ---------------------------------------------------------------------------


def _gdp_delta_curve(eps: float, mu: float) -> float:
    return float(
        st.norm.cdf(-eps / mu + mu / 2)
        - np.exp(eps) * st.norm.cdf(-eps / mu - mu / 2)
    )


def gdp_mu_from_eps_delta(eps: float, delta: float) -> float:
    """Smallest mu s.t. mu-GDP implies (eps, delta)-DP. mu=0 returned for
    eps below 1e-6 (numerically perfectly private regime)."""
    if eps < 1e-6:
        return 0.0
    f = lambda mu: _gdp_delta_curve(eps, mu) - delta
    lo, hi = 1e-4, 100.0
    while f(lo) > 0 and lo > 1e-15:
        lo /= 10.0
    return float(brentq(f, lo, hi, xtol=1e-12))


# ---------------------------------------------------------------------------
# mu → AUC bound for the Mahloujifar (2022) f-DP MIA test
# ---------------------------------------------------------------------------


def auc_bound_from_mu(mu: float) -> float:
    """Tight AUC bound for mu-GDP, balanced classes: AUC ≤ Φ(mu / sqrt(2)).

    For the optimal mu-GDP distinguisher between N(0, 1) and N(mu, 1),
      AUC = P(X_member > X_nonmember)
          = P(N(mu, 2) > 0) = Φ(mu / sqrt(2)).
    The related quantity Φ(mu / 2) is the optimal *balanced accuracy*
      bal_acc = (1 + advantage) / 2 = Φ(mu / 2),  advantage = 2 Φ(mu/2) - 1,
    which is what an earlier revision of this routine returned. Per the
    f-DP→MIA-AUC translation of Mahloujifar (2022), the AUC upper bound
    is Φ(mu/sqrt(2)); using Φ(mu/2) underestimates the AUC upper bound.
    """
    return float(st.norm.cdf(mu / np.sqrt(2.0)))


# ---------------------------------------------------------------------------
# Linear-mu group privacy at group size k
# ---------------------------------------------------------------------------


def linear_mu_group_auc_bound(
    sigma: float,
    k: int,
    n: int = int(TOTAL_SEQUENCES),
    batch: int = BATCH_SIZE,
    t: int = ITERATIONS,
    target_delta: float = TARGET_DELTA,
) -> tuple[float, float, float]:
    """Headline bound at noise multiplier `sigma`, group size `k`.

    Returns (eps_seq, mu_seq, auc_bound_k):
      eps_seq      = per-sequence eps at this sigma
      mu_seq       = the mu implied by (eps_seq, delta) via Gaussian-DP
      auc_bound_k  = Φ(k * mu_seq / 2)  — linear-mu group privacy upper bound
    """
    eps_seq = per_sequence_eps_via_truncated(sigma, n=n, batch=batch, t=t,
                                             target_delta=target_delta)
    mu_seq = gdp_mu_from_eps_delta(eps_seq, target_delta)
    auc = auc_bound_from_mu(k * mu_seq)
    return eps_seq, mu_seq, auc
