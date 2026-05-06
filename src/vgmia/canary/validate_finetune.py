"""Per-run validator for P5 calibration fine-tunes.

Consumes artifacts/p5_calibration/eps{N}/results.json (produced by
vgmia.canary.finetune) and writes validation.json per the schema in
docs/p5_specification.md §2.6.5:

  status                          : "PASS" | "FAIL"
  checks
    control_auc_in_range          : control AUC ∈ [0.45, 0.55]
    canary_nll_lower_than_baseline: post NLL on canary < baseline NLL on canary
    monotonic_within_run          : training loss decreases overall (smoothed)
    no_nans                       : no NaN/Inf in losses or NLLs
  headline_auc / ci               : member=canaries, nonmember=controls
  exploratory_auc / ci            : same; (kept identical here — separate cells
                                     of the headline corpus aren't applicable to
                                     the canary calibration; a future revision
                                     can compute multiple cells)

The headline cell consumed downstream by p5_aggregate.py is the canary
vs control AUC (member-vs-nonmember by construction). Bootstrap CI at
doc level.

Usage:
  python -m vgmia.canary.validate_finetune --eps-dir artifacts/p5_calibration/eps8
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("p5_validate")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

CONTROL_AUC_RANGE = (0.45, 0.55)
N_BOOT = 10_000
SEED = 1337


def membership_signal_threshold(target_eps: float) -> float:
    """Eps-aware lower bound on post-finetune canary-vs-control AUC.

    Tighter privacy → smaller membership signal → lower threshold.
    Calibrated against the user-stated quick-check: at target_eps=8,
    require AUC > 0.55 on the 10v10 toy. Extended to other ε:
      ε ≤ 1   → 0.51 (near-baseline; mostly a no-NaN sanity check)
      ε ≤ 4   → 0.53
      ε ≤ 8   → 0.55  (the user's anchor)
      ε > 8   → 0.60
    """
    if target_eps <= 1:
        return 0.51
    if target_eps <= 4:
        return 0.53
    if target_eps <= 8:
        return 0.55
    return 0.60


def _auc(member_scores: list[float], nonmember_scores: list[float]) -> float:
    """Score is *low* NLL → likelier member. AUC computed accordingly."""
    if not member_scores or not nonmember_scores:
        return float("nan")
    m = np.asarray(member_scores)
    nm = np.asarray(nonmember_scores)
    # member should have lower NLL (likelier) → use -nll as score.
    s_m, s_nm = -m, -nm
    n_m, n_nm = len(s_m), len(s_nm)
    cat = np.concatenate([s_m, s_nm])
    ranks = cat.argsort().argsort() + 1
    rank_m = ranks[:n_m].sum()
    auc = (rank_m - n_m * (n_m + 1) / 2) / (n_m * n_nm)
    return float(auc)


def _bootstrap_auc(member_scores: list[float], nonmember_scores: list[float],
                   n_boot: int, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    aucs = []
    m = np.asarray(member_scores)
    nm = np.asarray(nonmember_scores)
    if len(m) == 0 or len(nm) == 0:
        return float("nan"), float("nan"), float("nan")
    for _ in range(n_boot):
        m_boot = rng.choice(m, size=len(m), replace=True)
        nm_boot = rng.choice(nm, size=len(nm), replace=True)
        aucs.append(_auc(m_boot.tolist(), nm_boot.tolist()))
    aucs = np.asarray(aucs)
    point = _auc(member_scores, nonmember_scores)
    lo, hi = float(np.quantile(aucs, 0.025)), float(np.quantile(aucs, 0.975))
    return point, lo, hi


def _check_monotonic(losses: list[float], window: int = 8) -> tuple[bool, float]:
    if not losses or len(losses) < 4:
        return True, 0.0  # too short to assess
    arr = np.asarray(losses, dtype=float)
    if np.any(~np.isfinite(arr)):
        return False, float("nan")
    if len(arr) < window * 2:
        # plain endpoints check
        delta = float(arr[-1] - arr[0])
        return delta < 0.05, delta  # tolerate small uptick
    pre = arr[:window].mean()
    post = arr[-window:].mean()
    delta = float(post - pre)
    return delta < 0.05, delta


def _check_no_nans(arrays: list[list[float] | None]) -> bool:
    for arr in arrays:
        if arr is None:
            continue
        a = np.asarray(arr, dtype=float)
        if np.any(~np.isfinite(a)):
            return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps-dir", type=Path, required=True,
                    help="artifacts/p5_calibration/eps{N}/")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    results_path = args.eps_dir / "results.json"
    validation_path = args.eps_dir / "validation.json"
    if not results_path.exists():
        raise SystemExit(f"missing {results_path}; run finetune first")
    r = json.loads(results_path.read_text())

    # Compute control AUC on baseline (= calibration honesty: at any ε, the
    # baseline model should NOT distinguish canaries from controls because
    # canaries haven't been trained on yet)
    baseline_canary = r.get("baseline_canary_nll", []) or []
    baseline_control = r.get("baseline_control_nll", []) or []
    post_canary = r.get("post_canary_nll", []) or []
    post_control = r.get("post_control_nll", []) or []

    control_auc_baseline, _, _ = _bootstrap_auc(
        baseline_canary, baseline_control, args.n_boot, args.seed,
    ) if baseline_canary and baseline_control else (float("nan"), float("nan"), float("nan"))
    log.info("baseline canary-vs-control AUC: %.4f (sanity: should be ≈0.5)",
             control_auc_baseline)

    # Headline AUC = post canary-vs-control (member = canaries by construction
    # because they were in training set; nonmember = controls held out)
    headline_auc, headline_lo, headline_hi = _bootstrap_auc(
        post_canary, post_control, args.n_boot, args.seed,
    )
    log.info("post-finetune canary-vs-control AUC: %.4f [%.4f, %.4f]",
             headline_auc, headline_lo, headline_hi)

    target_eps = float(r.get("target_eps_per_sequence") or 8.0)
    auc_threshold = membership_signal_threshold(target_eps)
    log.info("membership-signal threshold at target_eps=%.2f: AUC > %.2f",
             target_eps, auc_threshold)

    mono_ok, mono_delta = _check_monotonic(r.get("training_loss_per_step", []))
    checks = {
        "control_auc_in_range": {
            "value": control_auc_baseline,
            "ok": (CONTROL_AUC_RANGE[0] <= control_auc_baseline <= CONTROL_AUC_RANGE[1])
                  if np.isfinite(control_auc_baseline) else False,
        },
        "canary_nll_lower_than_baseline": {
            "value": float(np.mean(baseline_canary) - np.mean(post_canary))
                     if baseline_canary and post_canary else float("nan"),
            "ok": (np.mean(post_canary) < np.mean(baseline_canary))
                  if (baseline_canary and post_canary) else False,
        },
        "monotonic_within_run": {
            "value": mono_delta,
            "ok": mono_ok,
        },
        "membership_signal_exists": {
            "value": headline_auc,
            "threshold": auc_threshold,
            "target_eps": target_eps,
            "ok": (np.isfinite(headline_auc) and headline_auc > auc_threshold),
        },
        "no_nans": {
            "ok": _check_no_nans([
                r.get("training_loss_per_step"),
                r.get("baseline_canary_nll"),
                r.get("baseline_control_nll"),
                r.get("post_canary_nll"),
                r.get("post_control_nll"),
            ]),
        },
    }

    status = "PASS" if all(c["ok"] for c in checks.values()) else "FAIL"
    log.info("validator status: %s", status)

    # Explicit metrics requested by the v2 production-tiebreaker spec
    # (2026-05-01): baseline + post canary-vs-control AUC separately,
    # the delta between them, and per-population NLL drops so the
    # source of any AUC change is unambiguous.
    canary_nll_drop = (
        float(np.mean(baseline_canary) - np.mean(post_canary))
        if baseline_canary and post_canary else float("nan")
    )
    control_nll_drop = (
        float(np.mean(baseline_control) - np.mean(post_control))
        if baseline_control and post_control else float("nan")
    )
    delta_post_minus_baseline = (
        float(headline_auc - control_auc_baseline)
        if np.isfinite(headline_auc) and np.isfinite(control_auc_baseline)
        else float("nan")
    )

    out = {
        "eps_per_sequence": r.get("target_eps_per_sequence"),
        "sigma_used": r.get("sigma_used"),
        "status": status,
        "checks": checks,
        "baseline_canary_vs_control_auc": float(control_auc_baseline)
            if np.isfinite(control_auc_baseline) else float("nan"),
        "post_canary_vs_control_auc": float(headline_auc),
        "delta_post_minus_baseline": delta_post_minus_baseline,
        "canary_nll_drop": canary_nll_drop,
        "control_nll_drop": control_nll_drop,
        "headline_auc": headline_auc,
        "headline_ci_lo": headline_lo,
        "headline_ci_hi": headline_hi,
        # See module docstring: exploratory cell mirrors headline for canary
        # calibration. p5_aggregate.py reads both keys.
        "exploratory_auc": headline_auc,
        "exploratory_ci_lo": headline_lo,
        "exploratory_ci_hi": headline_hi,
        "n_canary": r.get("n_canary"),
        "n_control": r.get("n_control"),
        "wall_seconds": r.get("wall_seconds_finetune"),
        "toy": r.get("toy", False),
    }
    # Cast numpy bools/floats to native Python types for JSON.
    def _native(o):
        if isinstance(o, dict):
            return {k: _native(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_native(v) for v in o]
        if isinstance(o, (np.bool_, bool)):
            return bool(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.integer):
            return int(o)
        return o
    validation_path.write_text(json.dumps(_native(out), indent=2))
    log.info("wrote %s", validation_path)
    print(status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
