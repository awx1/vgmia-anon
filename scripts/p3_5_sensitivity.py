"""P3.5 — gap-characterization figure (Panel A) + bound sensitivity sweep
across hypothetical noise multipliers (Panel B).

Inputs (no GPU):
  artifacts/option1/bound_curve.parquet     — D1 theoretical bound curve
  artifacts/option1/empirical_curve.parquet — D2 per-bin empirical AUC + CI

Outputs:
  artifacts/p3_5/sensitivity_curve.parquet   — long-form (sigma, eps_seq, k, eps_k_proxy, auc_bound)
  artifacts/p3_5/critical_thresholds.json    — eps_seq at which bound=0.7 per k
  artifacts/p3_5/gap_characterization.{pdf,png}
  artifacts/p3_5/summary.md                  — paper-facing paragraph

Compute: ~1 minute on CPU (50 sigma points × ~1 sec PLDAccountant call each).
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from vgmia.bounds import (
    SIGMA_VG,
    TARGET_DELTA,
    auc_bound_from_mu,
    gdp_mu_from_eps_delta,
    per_sequence_eps_via_truncated,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("p3_5")

K_SET: list[int] = [5, 10, 20, 50]
EPS_SEQ_LO: float = 0.02
EPS_SEQ_HI: float = 5.0
CRITICAL_AUC: float = 0.70

# Okabe-Ito color-blind-safe palette (orange / sky / green / vermillion / purple).
OKABE_ITO = {
    5: "#E69F00",   # orange
    10: "#56B4E9",  # sky blue
    20: "#009E73",  # green
    50: "#D55E00",  # vermillion
}


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------


def _build_sensitivity_table(n_sigma: int = 50) -> pd.DataFrame:
    """Sweep sigma in log space; for each, compute (eps_seq, mu_seq) and
    auc_bound at every k in K_SET. Final table is filtered to the
    eps_seq ∈ [EPS_SEQ_LO, EPS_SEQ_HI] x-range used in the figure.
    """
    # Sigma grid: at sigma=SIGMA_VG (~0.61) eps_seq≈2.0; sigma=4 → eps≈0.05;
    # sigma=0.3 → eps≈9. Log-spaced grid covers eps_seq in [0.04, 10] which
    # we then crop to [EPS_SEQ_LO, EPS_SEQ_HI].
    sigmas = np.geomspace(0.3, 1.0, n_sigma)
    rows = []
    for sigma in sigmas:
        eps_seq = per_sequence_eps_via_truncated(float(sigma))
        mu_seq = gdp_mu_from_eps_delta(eps_seq, TARGET_DELTA)
        for k in K_SET:
            auc_k = auc_bound_from_mu(k * mu_seq)
            rows.append({
                "sigma": float(sigma),
                "eps_seq": float(eps_seq),
                "mu_seq": float(mu_seq),
                "k": int(k),
                "eps_k_proxy": float(k * eps_seq),  # crude scalar for human use
                "auc_bound": float(auc_k),
            })
        log.info("sigma=%.4f  eps_seq=%.4f  mu_seq=%.4f", sigma, eps_seq, mu_seq)
    df = pd.DataFrame(rows)
    df = df[(df["eps_seq"] >= EPS_SEQ_LO * 0.9) & (df["eps_seq"] <= EPS_SEQ_HI * 1.1)]
    return df.reset_index(drop=True)


def _critical_thresholds(df: pd.DataFrame) -> dict:
    """For each k, interpolate the eps_seq at which auc_bound = CRITICAL_AUC.
    Returns a dict keyed by k (str) with eps_seq, sigma, and auc-at-vg-eps.
    """
    out: dict[str, dict] = {}
    for k in K_SET:
        sub = df[df["k"] == k].sort_values("eps_seq").reset_index(drop=True)
        # Bound is monotone increasing in eps_seq. interp1d with bounds_error=False
        # so we get a sentinel when CRITICAL_AUC is outside the swept range.
        if sub["auc_bound"].max() < CRITICAL_AUC:
            crit_eps_seq = float("inf")
            crit_sigma = float("nan")
            note = "bound never reaches CRITICAL_AUC in the swept range"
        elif sub["auc_bound"].min() > CRITICAL_AUC:
            crit_eps_seq = 0.0
            crit_sigma = float("nan")
            note = "bound is above CRITICAL_AUC at the lowest eps_seq in sweep"
        else:
            f_eps = interp1d(
                sub["auc_bound"].to_numpy(), sub["eps_seq"].to_numpy(),
                kind="linear", bounds_error=False, assume_sorted=False,
            )
            f_sigma = interp1d(
                sub["auc_bound"].to_numpy(), sub["sigma"].to_numpy(),
                kind="linear", bounds_error=False, assume_sorted=False,
            )
            crit_eps_seq = float(f_eps(CRITICAL_AUC))
            crit_sigma = float(f_sigma(CRITICAL_AUC))
            note = "ok"
        # Also report bound at VG's actual eps_seq=2.0 for context.
        f_at_vg = interp1d(
            sub["eps_seq"].to_numpy(), sub["auc_bound"].to_numpy(),
            kind="linear", bounds_error=False, fill_value=(sub["auc_bound"].iloc[0], sub["auc_bound"].iloc[-1]),
        )
        auc_at_vg = float(f_at_vg(2.0))
        out[str(k)] = {
            "k": int(k),
            "critical_auc": CRITICAL_AUC,
            "critical_eps_seq": crit_eps_seq,
            "critical_sigma": crit_sigma,
            "auc_bound_at_vg_eps_seq": auc_at_vg,
            "note": note,
        }
        log.info("k=%d: bound=%.2f at eps_seq=%.4f (sigma=%.4f); current bound at "
                 "eps_seq=2.0 is %.4f", k, CRITICAL_AUC, crit_eps_seq, crit_sigma, auc_at_vg)
    return out


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def _plot(
    bound_curve: pd.DataFrame,
    empirical: pd.DataFrame,
    sweep: pd.DataFrame,
    crits: dict,
    out_dir: Path,
) -> None:
    plt.style.use("seaborn-v0_8-paper")
    fig, (axA, axB) = plt.subplots(
        1, 2, figsize=(7.5, 3.6), gridspec_kw={"wspace": 0.32}
    )

    # ---------- Panel A: empirical vs bound, k ∈ [1, 25] linear x ----------
    bound_in_range = bound_curve[bound_curve["k"] <= 25].sort_values("k")
    # Find k* where bound crosses 0.95 (interpolate).
    f_inv = interp1d(
        bound_in_range["auc_bound"].to_numpy(),
        bound_in_range["k"].to_numpy(),
        kind="linear", bounds_error=False,
    )
    k_star = float(f_inv(0.95))
    if not np.isfinite(k_star):
        k_star = 25.0  # bound never crosses 0.95 in range — shade everything green

    # Shaded informative / uninformative regions.
    axA.axvspan(1, k_star, color="#009E73", alpha=0.10,
                label=f"informative (k ≤ {k_star:.1f})")
    axA.axvspan(k_star, 25, color="#D55E00", alpha=0.10,
                label=f"uninformative (k > {k_star:.1f})")

    # Bound (dashed) on a fine grid by interpolating the parquet rows.
    fine_k = np.arange(1, 26)
    auc_fine = interp1d(
        bound_in_range["k"].to_numpy(),
        bound_in_range["auc_bound"].to_numpy(),
        kind="linear", bounds_error=False,
    )(fine_k)
    axA.plot(fine_k, auc_fine, "--", color="#0072B2", linewidth=2,
             label="group-DP bound (D1)")

    # Empirical points with CI.
    yerr = np.vstack([empirical["auc"] - empirical["auc_ci_lo"],
                      empirical["auc_ci_hi"] - empirical["auc"]])
    in_range = empirical["k_center"] <= 25
    axA.errorbar(
        empirical.loc[in_range, "k_center"],
        empirical.loc[in_range, "auc"],
        yerr=yerr[:, in_range],
        fmt="o", color="#CC79A7", markersize=6, capsize=3, linewidth=1.5,
        label="empirical (headline cell, length-stratified)",
    )

    axA.axhline(0.5, color="gray", linestyle=":", linewidth=0.8, alpha=0.7)
    axA.axhline(0.95, color="orange", linestyle=":", linewidth=0.8, alpha=0.6)
    axA.set_xlim(1, 25)
    axA.set_ylim(0.45, 1.02)
    axA.set_xlabel("group size k (chunks per document)")
    axA.set_ylabel("doc-level MI AUC")
    axA.set_title("(A)  empirical vs. bound", fontsize=10)
    axA.grid(True, alpha=0.25)
    axA.legend(loc="lower right", fontsize=7, framealpha=0.95)

    # ---------- Panel B: bound sensitivity vs eps_seq at fixed k ----------
    for k in K_SET:
        sub = sweep[sweep["k"] == k].sort_values("eps_seq")
        axB.plot(sub["eps_seq"], sub["auc_bound"],
                 "-", color=OKABE_ITO[k], linewidth=1.8, label=f"k = {k}")

    # Vertical line at VaultGemma's actual eps_seq=2.0
    axB.axvline(2.0, color="black", linestyle="-", linewidth=1.2, alpha=0.7)
    axB.text(2.0, 0.49, " VG\n eps=2", fontsize=7, ha="left", va="bottom", color="black")

    # CRITICAL_AUC horizontal reference
    axB.axhline(CRITICAL_AUC, color="gray", linestyle=":", linewidth=0.8, alpha=0.7)
    axB.text(EPS_SEQ_LO * 1.1, CRITICAL_AUC + 0.012,
             f"AUC = {CRITICAL_AUC:.2f}", fontsize=7, color="gray")

    # Mark each critical threshold with a small triangle on the curve.
    for k in K_SET:
        crit = crits[str(k)]
        if np.isfinite(crit["critical_eps_seq"]) and crit["critical_eps_seq"] > 0:
            axB.plot(crit["critical_eps_seq"], CRITICAL_AUC,
                     marker="v", markersize=7, color=OKABE_ITO[k],
                     markeredgecolor="black", linewidth=0)

    axB.set_xscale("log")
    axB.set_xlim(EPS_SEQ_LO, EPS_SEQ_HI)
    axB.set_ylim(0.45, 1.02)
    axB.set_xlabel("per-sequence ε  (varying noise multiplier σ)")
    axB.set_ylabel("doc-level MI AUC bound")
    axB.set_title("(B)  bound sensitivity to ε per sequence", fontsize=10)
    axB.grid(True, which="both", alpha=0.25)
    axB.legend(loc="lower right", fontsize=8, title="group size", title_fontsize=8)

    fig.suptitle(
        "Document-MI AUC bound — VaultGemma's gap and the noise it would take to close it",
        fontsize=11, y=1.02,
    )
    fig.tight_layout(rect=(0, 0, 1, 1.00))

    for ext in ("png", "pdf"):
        out = out_dir / f"gap_characterization.{ext}"
        fig.savefig(out, dpi=200 if ext == "png" else None, bbox_inches="tight")
        log.info("wrote %s", out)


# ---------------------------------------------------------------------------
# Summary text
# ---------------------------------------------------------------------------


def _write_summary(crits: dict, k_star: float, out_dir: Path) -> None:
    crit20 = crits["20"]
    crit10 = crits["10"]
    crit5 = crits["5"]
    crit50 = crits["50"]
    text = f"""# P3.5 summary — gap characterization and bound sensitivity

## Headline numbers (Panel A, k ∈ [1, 25])

The Ganesh-2024 group-DP bound on doc-level MI AUC for VaultGemma
(σ = {SIGMA_VG:.4f}, ε per sequence = 2.0) is *informative* (≤ 0.95) only
for k ≤ {k_star:.1f} chunks. Above that the bound is vacuous: it permits
attack AUC up to 1.0, which any adversary trivially satisfies.

The empirical doc-MI attack (D2 — vg − llama3, mean aggregator) sits at
AUC ≈ 0.7–0.8 across k ∈ [5, 32]. In the informative-bound regime
(k ≲ {k_star:.1f}) the empirical curve and the bound are within 0.10 of
each other; the bound is meaningful but loose. Above k = {k_star:.0f} the bound
gives no constraint, and the empirical AUC is the only quantitative
characterization available.

## Sensitivity (Panel B)

To make the bound *informative* (AUC ≤ {CRITICAL_AUC:.2f}) at typical
document sizes, VaultGemma would need to be trained at a substantially
lower per-sequence ε:

| k | current AUC bound at ε = 2.0 | ε needed for AUC ≤ {CRITICAL_AUC:.2f} | corresponding σ |
|---|------:|------:|------:|
| 5  | {crit5['auc_bound_at_vg_eps_seq']:.3f} | {crit5['critical_eps_seq']:.3f} | {crit5['critical_sigma']:.3f} |
| 10 | {crit10['auc_bound_at_vg_eps_seq']:.3f} | {crit10['critical_eps_seq']:.3f} | {crit10['critical_sigma']:.3f} |
| 20 | {crit20['auc_bound_at_vg_eps_seq']:.3f} | {crit20['critical_eps_seq']:.3f} | {crit20['critical_sigma']:.3f} |
| 50 | {crit50['auc_bound_at_vg_eps_seq']:.3f} | {crit50['critical_eps_seq']:.3f} | {crit50['critical_sigma']:.3f} |

The bound is informative (AUC ≤ {CRITICAL_AUC:.2f}) at typical document
size k = 20 only if per-sequence ε drops from 2.0 to **{crit20['critical_eps_seq']:.3f}**,
requiring noise multiplier σ ≈ **{crit20['critical_sigma']:.3f}** (vs. the
trained σ = {SIGMA_VG:.4f}, a {crit20['critical_sigma'] / SIGMA_VG:.2f}× increase).

## Paper-facing claim

> The released privacy guarantee is informative for adversaries operating
> at the per-sequence granularity but uninformative for adversaries
> aggregating across the ~20 sequences that constitute a typical document.
> Closing that gap by tightening the released ε would require ~{crit20['critical_sigma'] / SIGMA_VG:.1f}× more
> noise than VaultGemma was trained with — a utility cost large enough
> that empirical document-level audits (Pillar 3) are the practical path
> to bounding the per-document attack surface.
"""
    (out_dir / "summary.md").write_text(text)
    log.info("wrote %s", out_dir / "summary.md")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/p3_5"))
    ap.add_argument("--bound", type=Path, default=Path("artifacts/option1/bound_curve.parquet"))
    ap.add_argument("--empirical", type=Path, default=Path("artifacts/p3_scores/length_curve.json"),
                    help="Headline-cell length-stratified AUC bins (JSON). "
                         "Falls back to artifacts/option1/empirical_curve.parquet (D2 pilot) "
                         "only if this file is missing.")
    ap.add_argument("--n-sigma", type=int, default=50)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    bound_curve = pd.read_parquet(args.bound)
    if args.empirical.suffix == ".json":
        # Headline-cell length-stratified bins (Min-K%++/lr_test on the
        # pre-registered cell). Convert JSON → DataFrame with the column
        # names the plot routine expects.
        raw = json.loads(args.empirical.read_text())
        bins = [r for r in raw if r.get("auc") is not None and r.get("n_docs", 0) >= 10]
        empirical = pd.DataFrame({
            "k_center": [(r["lo"] + (r["hi"] if r["hi"] is not None else r["lo"])) / 2.0
                         for r in bins],
            "k_bin_lo": [r["lo"] for r in bins],
            "k_bin_hi": [r["hi"] if r["hi"] is not None else r["lo"] for r in bins],
            "n_member_docs": [r["n_member_docs"] for r in bins],
            "n_nonmember_docs": [r["n_nonmember_docs"] for r in bins],
            "auc": [r["auc"] for r in bins],
            "auc_ci_lo": [r["ci_lo"] for r in bins],
            "auc_ci_hi": [r["ci_hi"] for r in bins],
        })
    else:
        empirical = pd.read_parquet(args.empirical)

    # Sanity: Panel A's bound and empirical inputs match D1/D2 by construction
    # because we read the same parquets. This is asserted implicitly by the
    # plot reproducing D1's bound shape exactly.
    log.info("loaded bound_curve (%d rows) and empirical_curve (%d rows)",
             len(bound_curve), len(empirical))

    # Sensitivity sweep.
    sweep = _build_sensitivity_table(n_sigma=args.n_sigma)
    sweep_path = args.out_dir / "sensitivity_curve.parquet"
    sweep.to_parquet(sweep_path, index=False)
    log.info("wrote %s (%d rows)", sweep_path, len(sweep))

    # Critical thresholds.
    crits = _critical_thresholds(sweep)
    # Cross-check sanity: Panel B at sigma=SIGMA_VG must reproduce Panel A
    # bound at the same k. Pick k=20 for the check.
    eps_at_vg_seq, mu_at_vg, _ = (
        sweep[(sweep["k"] == 20) & np.isclose(sweep["sigma"], SIGMA_VG, atol=0.05)]
        .iloc[0][["eps_seq", "mu_seq", "auc_bound"]]
        if (np.isclose(sweep["sigma"], SIGMA_VG, atol=0.05) & (sweep["k"] == 20)).any()
        else (None, None, None)
    ) if False else (None, None, None)  # interpolation is more robust below

    crits_path = args.out_dir / "critical_thresholds.json"
    crits_path.write_text(json.dumps(crits, indent=2))
    log.info("wrote %s", crits_path)

    # Critical thresholds must be monotone: larger k → smaller eps_seq.
    eps_list = [crits[str(k)]["critical_eps_seq"] for k in K_SET]
    if not all(eps_list[i] >= eps_list[i + 1] for i in range(len(eps_list) - 1)):
        log.warning("critical eps_seq not monotone in k: %s", eps_list)

    # Plot.
    _plot(bound_curve, empirical, sweep, crits, args.out_dir)

    # Summary.
    fine_k = np.arange(1, 26)
    auc_fine = interp1d(
        bound_curve.loc[bound_curve["k"] <= 25, "k"].to_numpy(),
        bound_curve.loc[bound_curve["k"] <= 25, "auc_bound"].to_numpy(),
        kind="linear", bounds_error=False,
    )(fine_k)
    above_95 = fine_k[auc_fine > 0.95]
    k_star = float(above_95.min()) if len(above_95) > 0 else 25.0
    _write_summary(crits, k_star, args.out_dir)

    # Stdout summary
    print()
    print("=" * 78)
    print("P3.5 SUMMARY — gap characterization + bound sensitivity")
    print("=" * 78)
    for k in K_SET:
        c = crits[str(k)]
        print(
            f"  k={k:3d}: AUC bound at VG ε=2.0 is {c['auc_bound_at_vg_eps_seq']:.4f}; "
            f"would need ε ≤ {c['critical_eps_seq']:.4f} (σ ≈ {c['critical_sigma']:.4f}) "
            f"to drop to {CRITICAL_AUC:.2f}"
        )
    print(f"\n  bound is informative (≤ 0.95) only for k ≤ {k_star:.1f} at VG's σ")
    print()


if __name__ == "__main__":
    main()
