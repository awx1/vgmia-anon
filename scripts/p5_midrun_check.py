"""P5 mid-run check.

Reads three per-run validators from the anchor-first sweep
(eps in {1, 8, 16}) and decides whether the remaining sweep
points (eps in {2, 4, 6, 12}) should launch.

Inputs (must be locally present):
  artifacts/p5_calibration/eps1/validation.json
  artifacts/p5_calibration/eps8/validation.json
  artifacts/p5_calibration/eps16/validation.json

Schema of validation.json (one per fine-tune; see docs/p5_specification.md §3):
  {
    "eps_per_sequence": float,
    "status": "PASS" | "FAIL",
    "checks": {
      "control_auc_in_range": {"value": float, "ok": bool},
      "canary_nll_lower_than_baseline": {"value": float, "ok": bool},
      "monotonic_within_run": {"ok": bool},
      "no_nans": {"ok": bool}
    },
    "headline_auc": float,
    "headline_ci_lo": float,
    "headline_ci_hi": float,
    "exploratory_auc": float,
    "exploratory_ci_lo": float,
    "exploratory_ci_hi": float,
    "n_canary": int,
    "n_control": int,
    "wall_seconds": float
  }

Output:
  reports/p5_midrun_status.md   — verdict + supporting tables
  exit code 0 always (the verdict file is the contract).

Verdicts (written to status.md):
  CONTINUE_FULL_SWEEP            — launch eps in {2, 4, 6, 12}
  ADJUST_RANGE_THEN_CONTINUE     — bracket fails on the high side; extend sweep
  HALT                           — any FAIL, non-monotonic, or below-bracket

Empirical anchors (from artifacts/p3_scores/headline.json + chunk_vs_doc.json):
  HEADLINE_AUC      = 0.5764  (the load-bearing anchor; must be bracketed)
  EXPLORATORY_AUC   = 0.815   (secondary; bracket failure here is non-fatal)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from datetime import datetime, timezone

REQUIRED_EPS = (1, 8, 16)
HEADLINE_AUC = 0.5764
EXPLORATORY_AUC = 0.815
# Tolerance on bracket boundaries (allow CI slop):
BRACKET_TOL = 0.05
# Soft monotonicity tolerance: ci_hi(eps_low) ≤ ci_lo(eps_high) + this:
MONOTONIC_TOL = 0.05


def _read(eps: int, root: Path) -> dict:
    p = root / "artifacts/p5_calibration" / f"eps{eps}" / "validation.json"
    if not p.exists():
        return {"_missing": True, "_path": str(p)}
    return json.loads(p.read_text())


def _check_per_run(v: dict, eps: int) -> list[str]:
    """Returns a list of failure reasons for one run; empty list = PASS."""
    fails = []
    if v.get("_missing"):
        fails.append(f"validation.json missing at {v['_path']}")
        return fails
    if v.get("status") != "PASS":
        for k, c in v.get("checks", {}).items():
            if not c.get("ok"):
                fails.append(f"check '{k}' failed (value={c.get('value')})")
        if not fails:
            fails.append(f"status='{v.get('status')}' (no per-check breakdown)")
    return fails


def _monotonic_check(triples: list[tuple[int, float, float, float]]) -> tuple[bool, str]:
    """triples: [(eps, auc, ci_lo, ci_hi)] sorted by eps ascending.
    Returns (ok, reason_if_not_ok)."""
    for (eps_lo, auc_lo, _, ci_hi_lo), (eps_hi, auc_hi, ci_lo_hi, _) in zip(
        triples, triples[1:]
    ):
        if auc_hi < auc_lo:
            return False, (f"point AUC drops: eps={eps_lo} -> {eps_hi}, "
                            f"AUC {auc_lo:.4f} -> {auc_hi:.4f}")
        # Soft CI overlap: tolerate up to MONOTONIC_TOL of overlap.
        if ci_hi_lo > ci_lo_hi + MONOTONIC_TOL:
            return False, (f"CI overlap exceeds tolerance: "
                            f"eps={eps_lo} ci_hi={ci_hi_lo:.4f} > "
                            f"eps={eps_hi} ci_lo={ci_lo_hi:.4f} + {MONOTONIC_TOL}")
    return True, ""


def _bracket_check(target: float,
                    triples: list[tuple[int, float, float, float]],
                    label: str) -> tuple[str, str]:
    """Returns (status, reason). status in {'OK', 'BELOW', 'ABOVE'}.
    BELOW = target sits under all 3 curve points (sweep too high).
    ABOVE = target sits over all 3 curve points (sweep too low; extend up).
    OK    = target lies between min and max + tolerance."""
    aucs = [t[1] for t in triples]
    lo, hi = min(aucs), max(aucs)
    if target < lo - BRACKET_TOL:
        return "BELOW", f"{label} target {target} < curve min {lo:.4f} - {BRACKET_TOL}"
    if target > hi + BRACKET_TOL:
        return "ABOVE", f"{label} target {target} > curve max {hi:.4f} + {BRACKET_TOL}"
    return "OK", ""


def _table(triples: list[tuple[int, float, float, float]]) -> str:
    out = ["| eps | AUC | CI low | CI high |", "|---:|---:|---:|---:|"]
    for eps, auc, lo, hi in triples:
        out.append(f"| {eps} | {auc:.4f} | {lo:.4f} | {hi:.4f} |")
    return "\n".join(out)


def main(root: Path = Path(".")) -> int:
    runs = {eps: _read(eps, root) for eps in REQUIRED_EPS}

    # Per-run validator pass-check (gates everything else)
    per_run_fails: dict[int, list[str]] = {
        eps: _check_per_run(v, eps) for eps, v in runs.items()
    }

    out: list[str] = []
    out.append("# P5 mid-run status")
    out.append("")
    out.append(f"_Generated: {datetime.now(timezone.utc).isoformat()}_")
    out.append("")

    # Block 1: per-run validator status.
    out.append("## Per-run validator (anchor-first sweep)")
    out.append("")
    for eps in REQUIRED_EPS:
        fails = per_run_fails[eps]
        if not fails:
            out.append(f"- **eps={eps}:** PASS")
        else:
            out.append(f"- **eps={eps}:** FAIL — " + "; ".join(fails))
    out.append("")

    if any(per_run_fails.values()):
        verdict = "HALT"
        out.append(f"## Verdict: **{verdict}**")
        out.append("")
        out.append("One or more per-run validators failed. Do NOT launch the "
                    "remaining sweep. Investigate the failed run(s) before "
                    "any further fine-tunes.")
        Path("reports").mkdir(exist_ok=True)
        Path("reports/p5_midrun_status.md").write_text("\n".join(out) + "\n")
        print(verdict)
        return 0

    # Block 2: build the 3-point curves for both anchors.
    headline_triples: list[tuple[int, float, float, float]] = sorted(
        (eps, runs[eps]["headline_auc"], runs[eps]["headline_ci_lo"],
         runs[eps]["headline_ci_hi"]) for eps in REQUIRED_EPS
    )
    exploratory_triples: list[tuple[int, float, float, float]] = sorted(
        (eps, runs[eps]["exploratory_auc"], runs[eps]["exploratory_ci_lo"],
         runs[eps]["exploratory_ci_hi"]) for eps in REQUIRED_EPS
    )

    out.append("## Calibration curve (3-point, anchor-first)")
    out.append("")
    out.append("### Headline cell (`min_k_pct_plus_20 / vg_minus_llama3 / lr_test`)")
    out.append("")
    out.append(_table(headline_triples))
    out.append("")
    out.append("### Exploratory cell (`nll_mean / vg_only / mean`)")
    out.append("")
    out.append(_table(exploratory_triples))
    out.append("")

    # Block 3: monotonicity (headline is load-bearing; exploratory advisory)
    h_mono, h_reason = _monotonic_check(headline_triples)
    e_mono, e_reason = _monotonic_check(exploratory_triples)
    out.append("## Monotonicity")
    out.append("")
    out.append(f"- Headline cell: {'OK' if h_mono else 'NON-MONOTONIC — ' + h_reason}")
    out.append(f"- Exploratory cell: "
                f"{'OK' if e_mono else 'NON-MONOTONIC — ' + e_reason}")
    out.append("")

    # Block 4: bracket
    h_bracket, h_breason = _bracket_check(HEADLINE_AUC, headline_triples, "headline")
    e_bracket, e_breason = _bracket_check(EXPLORATORY_AUC, exploratory_triples,
                                           "exploratory")
    out.append("## Bracket")
    out.append("")
    out.append(f"- Headline anchor (target {HEADLINE_AUC}): {h_bracket}"
                + (f" — {h_breason}" if h_breason else ""))
    out.append(f"- Exploratory anchor (target {EXPLORATORY_AUC}): {e_bracket}"
                + (f" — {e_breason}" if e_breason else ""))
    out.append("")

    # Block 5: verdict logic (headline anchor + monotonicity are gating)
    if not h_mono:
        verdict = "HALT"
        rationale = ("Headline-cell calibration curve is non-monotonic; "
                      "fine-tune instability suspected. Do not launch "
                      "remaining sweep until the failing run is debugged.")
    elif h_bracket == "BELOW":
        verdict = "HALT"
        rationale = ("Headline empirical AUC sits below the entire sweep "
                      "range. The sweep is mis-targeted (too high). Re-anchor "
                      "before continuing.")
    elif h_bracket == "ABOVE":
        verdict = "ADJUST_RANGE_THEN_CONTINUE"
        rationale = ("Headline empirical AUC sits above the sweep's max "
                      "calibration AUC. Drop eps=12 from the remaining sweep "
                      "and replace with eps=24 (and possibly eps=32) to "
                      "extend the range upward; then continue.")
    else:
        verdict = "CONTINUE_FULL_SWEEP"
        rationale = ("Headline anchor is bracketed; calibration curve is "
                      "monotonic; per-run validators all PASS. Launch the "
                      "remaining 4 fine-tunes (eps=2, 4, 6, 12).")

    out.append(f"## Verdict: **{verdict}**")
    out.append("")
    out.append(rationale)
    out.append("")
    out.append("### Next action")
    out.append("")
    if verdict == "CONTINUE_FULL_SWEEP":
        out.append("Launch eps in {2, 4, 6, 12} per `docs/p5_specification.md`.")
    elif verdict == "ADJUST_RANGE_THEN_CONTINUE":
        out.append("Revise sweep: launch eps in {2, 4, 6, 24, 32} (or adjust per "
                    "the bracket diagnostic above), then re-run this check after "
                    "the highest new point completes.")
    else:
        out.append("Stop the sweep. Read the per-run logs for the failed eps "
                    "value(s); fix the root cause before any further fine-tunes.")

    Path("reports").mkdir(exist_ok=True)
    Path("reports/p5_midrun_status.md").write_text("\n".join(out) + "\n")
    print(verdict)
    return 0


if __name__ == "__main__":
    sys.exit(main())
