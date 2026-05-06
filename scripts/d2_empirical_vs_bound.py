"""D2 — Empirical doc-MI AUC vs theoretical bound (arxiv).

Pipeline
--------
1. Load VaultGemma per-chunk nll_mean and Llama-3 per-chunk ref_nll.
   Restrict to arxiv. Per-chunk attack signal = vg - llama3 (more
   negative = more memberlike).
2. Aggregate to document level by simple mean. Mean aggregator (NOT a
   calibrated lr_test) keeps the empirical attacker honest — the bound
   is on any MI adversary's AUC, and we want a strong-but-uncalibrated
   attack so the comparison is clean.
3. Bin documents by chunk count (the group size k). Five non-overlapping
   bins matching D1's bound-curve x-axis: centers 8/13/18/25/40 (the
   100+ centers from the spec are absent in our corpus — max is 48).
4. Per bin: AUC + 95% bootstrap CI. Doc-level resampling (chunks within
   a doc are correlated; chunk-level bootstrap underestimates uncertainty).
5. Overlay plot: theoretical bound from D1 as dashed line, empirical
   points with vertical CI bars at bin centers.
6. Decision per the day-2 rubric, comparing at the bin closest to k=20.

No GPU. Pure pandas + numpy + sklearn + matplotlib.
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
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.metrics import roc_auc_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("d2")

# ---------------------------------------------------------------------------
# Bin scheme — first 5 of the spec's recommended centers are within our
# arxiv corpus's chunks-per-doc range (max ~48). Centers 63/88/125/200 are
# unreachable for this corpus and are dropped.
# ---------------------------------------------------------------------------
BINS: list[tuple[int, int, int]] = [
    # (lo_inclusive, hi_inclusive, center)
    (5, 10, 8),
    (11, 15, 13),
    (16, 21, 18),
    (22, 32, 25),
    (33, 50, 40),
]
MIN_PER_SIDE = 25   # spec said ~30; using 25 lets bin k=40 (28+28) survive
                    # and we report it with a caveat.
N_BOOT = 5000
SEED = 1337


def _load_arxiv_signals() -> pd.DataFrame:
    vg_shards = sorted(Path("artifacts/p2_signals/vaultgemma").glob("shard_*.parquet"))
    vg = pd.concat([pq.read_table(p, columns=["doc_id", "chunk_idx", "nll_mean"]).to_pandas()
                    for p in vg_shards], ignore_index=True)
    log.info("loaded VaultGemma signals: %d chunk rows", len(vg))

    l3 = pq.read_table(
        "artifacts/p2_6_cross_cutoff/llama3_nll.parquet",
        columns=["doc_id", "chunk_idx", "ref_nll_llama3"],
    ).to_pandas()
    log.info("loaded Llama-3 NLL: %d chunk rows", len(l3))

    docs = pq.read_table(
        "artifacts/p1_corpus/documents.parquet",
        columns=["doc_id", "source", "split"],
    ).to_pandas()
    arxiv = docs[docs["source"] == "arxiv"][["doc_id", "split"]]
    log.info("arxiv docs: %d", len(arxiv))

    df = (
        vg.merge(l3, on=["doc_id", "chunk_idx"], how="inner", validate="one_to_one")
        .merge(arxiv, on="doc_id", how="inner", validate="many_to_one")
    )
    log.info("arxiv chunks (vg ∩ llama3): %d", len(df))
    df["signal"] = df["nll_mean"] - df["ref_nll_llama3"]   # negative = memberlike
    df["is_member"] = (df["split"] == "member_candidate").astype(int)
    return df


def _aggregate_to_docs(df: pd.DataFrame) -> pd.DataFrame:
    doc = df.groupby(["doc_id", "is_member"], as_index=False).agg(
        mean_signal=("signal", "mean"),
        n_chunks=("signal", "size"),
    )
    log.info("aggregated to %d docs", len(doc))
    return doc


def _bootstrap_auc(y: np.ndarray, score: np.ndarray, n_boot: int, rng) -> tuple[float, float, float]:
    n = len(y)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb, sb = y[idx], score[idx]
        if yb.min() == yb.max():       # degenerate: all same class
            continue
        boots.append(roc_auc_score(yb, sb))
    arr = np.asarray(boots)
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)), float(arr.std(ddof=1))


def _per_bin_auc(doc: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for lo, hi, center in BINS:
        sub = doc[(doc["n_chunks"] >= lo) & (doc["n_chunks"] <= hi)]
        n_m = int((sub["is_member"] == 1).sum())
        n_nm = int((sub["is_member"] == 0).sum())
        if n_m < MIN_PER_SIDE or n_nm < MIN_PER_SIDE:
            log.warning("bin k≈%d [%d,%d] has m=%d, nm=%d < %d/side; SKIPPING",
                        center, lo, hi, n_m, n_nm, MIN_PER_SIDE)
            continue
        y = sub["is_member"].to_numpy()
        # higher score => more memberlike. signal is more negative for members,
        # so score = -signal.
        score = -sub["mean_signal"].to_numpy()
        auc = float(roc_auc_score(y, score))
        ci_lo, ci_hi, boot_std = _bootstrap_auc(y, score, N_BOOT, rng)
        rows.append({
            "k_center": center,
            "k_bin_lo": lo,
            "k_bin_hi": hi,
            "n_member_docs": n_m,
            "n_nonmember_docs": n_nm,
            "auc": auc,
            "auc_ci_lo": ci_lo,
            "auc_ci_hi": ci_hi,
            "auc_boot_std": boot_std,
            "low_n_caveat": (n_m < 30) or (n_nm < 30),
        })
        log.info("k≈%d [%d,%d]: n_m=%d n_nm=%d AUC=%.4f CI=[%.4f, %.4f]",
                 center, lo, hi, n_m, n_nm, auc, ci_lo, ci_hi)
    return pd.DataFrame(rows)


def _plot(emp: pd.DataFrame, bound: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    # Theoretical bound (D1, headline column auc_bound)
    ax.plot(bound["k"], bound["auc_bound"],
            "b--", linewidth=2, alpha=0.8,
            label="theoretical group-DP bound on MI AUC (D1)")

    # Empirical points
    yerr = np.vstack([emp["auc"] - emp["auc_ci_lo"],
                       emp["auc_ci_hi"] - emp["auc"]])
    ax.errorbar(emp["k_center"], emp["auc"], yerr=yerr,
                fmt="o", color="crimson", markersize=8, capsize=4,
                linewidth=1.5,
                label="empirical doc-MI AUC (mean of vg-llama3, 95% boot CI)")

    # Annotations
    for _, r in emp.iterrows():
        marker = "*" if r["low_n_caveat"] else ""
        ax.annotate(
            f"{r['auc']:.3f}{marker}",
            xy=(r["k_center"], r["auc"]),
            xytext=(0, 10), textcoords="offset points",
            ha="center", fontsize=8, color="crimson",
        )

    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1, label="chance (AUC=0.5)")
    ax.axhline(0.95, color="orange", linestyle="--", linewidth=1, alpha=0.4,
               label="vacuous threshold (0.95)")

    ax.set_xscale("log")
    ax.set_xlabel("group size k (chunks per document)")
    ax.set_ylabel("AUC")
    ax.set_ylim(0.45, 1.02)
    ax.set_title("Empirical doc-MI AUC vs theoretical group-DP bound — arxiv")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "comparison.pdf")
    fig.savefig(out_dir / "comparison.png", dpi=120)
    plt.close(fig)


def _decide(emp: pd.DataFrame, bound: pd.DataFrame) -> dict:
    """Compare empirical AUC against the bound at bin nearest k=20."""
    # Closest empirical bin
    emp_idx = (emp["k_center"] - 20).abs().idxmin()
    emp_row = emp.loc[emp_idx]

    # Bound value at that exact k from the bound curve.
    bound_at_emp_k = float(
        bound.loc[bound["k"] == emp_row["k_center"], "auc_bound"].iloc[0]
        if (bound["k"] == emp_row["k_center"]).any()
        else np.interp(emp_row["k_center"], bound["k"], bound["auc_bound"])
    )

    # Also compute at k=20 of the bound curve for the rubric.
    bound_at_20 = float(bound.loc[bound["k"] == 20, "auc_bound"].iloc[0])

    gap = bound_at_emp_k - emp_row["auc"]

    if gap < -0.02:
        verdict = "VIOLATION"
        story = (
            "Empirical AUC exceeds the theoretical bound. Either a major "
            "finding (DP accounting bug or assumption violation) or our "
            "methodology is wrong. INVESTIGATE before claiming anything."
        )
    elif bound_at_emp_k > 0.95 and emp_row["auc"] < 0.85:
        # The "vacuous bound" interesting case: bound is uninformative
        # but empirical is informative. Pivot the paper.
        verdict = "VACUOUS_BOUND_INFORMATIVE_EMPIRICAL"
        story = (
            "Bound is essentially vacuous (≥0.95) at this k, but empirical "
            f"AUC = {emp_row['auc']:.4f} is well below 1.0 — the released "
            "DP guarantee translates to a vacuous document-level bound "
            "(uninformative, though technically still a bound). PIVOT: "
            "'released DP guarantees do not bound document-level "
            "adversaries informatively.'"
        )
    elif gap > 0.10:
        verdict = "LOOSE_BOUND"
        story = (
            f"Bound permits AUC ≤ {bound_at_emp_k:.4f}, empirical sits at "
            f"{emp_row['auc']:.4f} (gap {gap:.3f}). Strong story for "
            "Option 1: 'tight group-privacy bounds substantially overestimate "
            "achievable MI on real DP-pretrained LLM training.'"
        )
    elif 0.02 <= gap <= 0.10:
        verdict = "BOUND_PARTIALLY_INFORMATIVE"
        story = (
            f"Bound permits AUC ≤ {bound_at_emp_k:.4f}, empirical sits at "
            f"{emp_row['auc']:.4f} (gap {gap:.3f}). Reasonable story; less "
            "striking than the loose-bound case."
        )
    else:
        verdict = "BOUND_TIGHT"
        story = (
            f"|bound − empirical| = |{gap:.3f}| ≤ 0.02 — the bound is "
            "essentially attained. DP-SGD is tight at this scale. "
            "Publishable as confirmation but not as gap-finding; consider "
            "Option 2 framing instead."
        )

    return {
        "verdict": verdict,
        "story": story,
        "k_at_compared_bin": int(emp_row["k_center"]),
        "empirical_auc": float(emp_row["auc"]),
        "empirical_ci": [float(emp_row["auc_ci_lo"]), float(emp_row["auc_ci_hi"])],
        "bound_at_compared_bin": bound_at_emp_k,
        "bound_at_k20": bound_at_20,
        "gap": float(gap),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="artifacts/option1")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = _load_arxiv_signals()
    doc = _aggregate_to_docs(df)
    emp = _per_bin_auc(doc)

    if emp.empty:
        log.error("No bins survived the min-per-side filter. Aborting.")
        return

    pq.write_table(
        pa.Table.from_pandas(emp, preserve_index=False),
        out_dir / "empirical_curve.parquet",
        compression="zstd",
    )
    log.info("wrote %s", out_dir / "empirical_curve.parquet")

    bound = pd.read_parquet(out_dir / "bound_curve.parquet")
    _plot(emp, bound, out_dir)
    log.info("wrote %s and %s", out_dir / "comparison.pdf", out_dir / "comparison.png")

    decision = _decide(emp, bound)
    decision_text = (
        f"# D2 — Empirical AUC vs theoretical bound (arxiv)\n\n"
        f"**Verdict:** {decision['verdict']}\n\n"
        f"**Story:** {decision['story']}\n\n"
        f"## Compared at k = {decision['k_at_compared_bin']}\n"
        f"- empirical AUC: **{decision['empirical_auc']:.4f}** "
        f"(95% CI [{decision['empirical_ci'][0]:.4f}, {decision['empirical_ci'][1]:.4f}])\n"
        f"- bound at this k: **{decision['bound_at_compared_bin']:.4f}**\n"
        f"- bound at k=20 (reference): {decision['bound_at_k20']:.4f}\n"
        f"- gap (bound − empirical): **{decision['gap']:+.4f}**\n\n"
        f"## Per-bin breakdown\n\n"
        + emp.to_markdown(index=False, floatfmt=".4f") + "\n\n"
        f"## Sanity\n"
        f"- All AUC > 0.5: {(emp['auc'] > 0.5).all()}\n"
        f"- All AUC in [0.6, 0.95] plausible range: "
        f"{((emp['auc'] >= 0.6) & (emp['auc'] <= 0.95)).all()}\n"
        f"- Bins with low-N caveat (<30/side): "
        f"{int(emp['low_n_caveat'].sum())}\n\n"
        f"```json\n{json.dumps(decision, indent=2, sort_keys=True)}\n```\n"
    )
    (out_dir / "day2_decision.md").write_text(decision_text)
    log.info("wrote %s", out_dir / "day2_decision.md")

    # Stdout headline
    print()
    print("=" * 78)
    print("D2 — empirical vs theoretical bound (arxiv)")
    print("=" * 78)
    print(emp.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print()
    print(f"At k≈{decision['k_at_compared_bin']}:")
    print(f"  empirical AUC = {decision['empirical_auc']:.4f}  "
          f"(95% CI [{decision['empirical_ci'][0]:.4f}, {decision['empirical_ci'][1]:.4f}])")
    print(f"  bound          = {decision['bound_at_compared_bin']:.4f}")
    print(f"  gap            = {decision['gap']:+.4f}")
    print()
    print(f"Verdict: {decision['verdict']}")
    print(f"Story:   {decision['story']}")


if __name__ == "__main__":
    main()
