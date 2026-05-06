"""P3.5 — gap characterization figure: three empirical length curves
overlaid on the D1 theoretical bound.

Curves (all on arxiv, doc-level eval split, doc-level bootstrap CIs):

    1. nll_mean / mean / vg_only          — no reference subtraction
    2. nll_mean / mean / vg_minus_llama3  — strongest ref-controlled cell
    3. min_k_pct_plus_20 / lr_test / vg_minus_llama3 — pre-registered headline

Binning matches D2's k-centered scheme (5/13/18/25; the 33–50 bin sits
outside the [1, 25] x-range used here). Bound source: D1's
artifacts/option1/bound_curve.parquet, column auc_bound.

Reuses the P3 split (seed 1337, calib_frac 0.30). lr_test KDE is fit on
the calibration split; mean curves use eval-split docs only so all three
curves describe the same eval population.

Outputs:
    artifacts/p3_scores/length_curves_3way.parquet
    artifacts/p3_scores/length_curves_3way.json
    artifacts/p3_scores/gap_characterization.png
    artifacts/p3_scores/gap_characterization.pdf
"""
from __future__ import annotations

import argparse
import glob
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

from vgmia.calibrate import LRCalibrator
from vgmia.metrics import _fast_auc, bootstrap_auc

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("p3_5")

# Bin scheme — D2's centers (5-10/11-15/16-21/22-32 are inside k≤25;
# the 33–50 bin is outside the headline x-range and is omitted from
# the figure but still computed for the parquet).
BINS: list[tuple[int, int, int]] = [
    (5, 10, 8),
    (11, 15, 13),
    (16, 21, 18),
    (22, 32, 25),
    (33, 50, 40),
]
MIN_PER_SIDE = 25
N_BOOT = 5000
SEED = 1337
CALIB_FRAC = 0.30


# ---------------------------------------------------------------------------
# Loading + split (matches scripts/p3_score.py exactly)
# ---------------------------------------------------------------------------


def _load_arxiv() -> pd.DataFrame:
    def _concat(model: str) -> pd.DataFrame:
        d = Path(f"artifacts/p2_signals/{model}")
        if not d.exists():
            return pd.DataFrame()
        return pd.concat(
            [pd.read_parquet(p) for p in sorted(d.glob("shard_*.parquet"))],
            ignore_index=True,
        )

    vg = _concat("vaultgemma")[["doc_id", "chunk_idx", "nll_mean", "min_k_pct_plus_20"]]
    l3 = _concat("llama3_8b").rename(
        columns={"nll_mean": "l3_nll_mean", "min_k_pct_plus_20": "l3_min_k_pct_plus_20"}
    )[["doc_id", "chunk_idx", "l3_nll_mean", "l3_min_k_pct_plus_20"]]
    docs = pd.read_parquet("artifacts/p1_corpus/documents.parquet")
    docs["is_member"] = docs["split"].isin(["member", "member_candidate"])
    arxiv_ids = docs.loc[docs["source"] == "arxiv", ["doc_id", "is_member"]]
    df = vg.merge(l3, on=["doc_id", "chunk_idx"], how="inner").merge(arxiv_ids, on="doc_id")
    log.info("arxiv chunks joined: %d", len(df))
    return df


def _make_split(df: pd.DataFrame, seed: int = SEED, frac: float = CALIB_FRAC) -> dict[str, str]:
    rng = np.random.default_rng(seed)
    out: dict[str, str] = {}
    docs = df[["doc_id", "is_member"]].drop_duplicates()
    for is_m in [True, False]:
        ids = docs.loc[docs["is_member"] == is_m, "doc_id"].to_numpy()
        ids = ids[rng.permutation(len(ids))]
        n_cal = int(round(frac * len(ids)))
        for d in ids[:n_cal]:
            out[d] = "calibration"
        for d in ids[n_cal:]:
            out[d] = "eval"
    return out


# ---------------------------------------------------------------------------
# Three doc-level score functions — return (doc_id, score, is_member)
# ---------------------------------------------------------------------------


def _doc_mean(df_chunks: pd.DataFrame, value_col: str, sign: int) -> pd.DataFrame:
    g = (
        df_chunks.groupby("doc_id", sort=False)
        .agg(score=(value_col, "mean"), is_member=("is_member", "first"))
        .reset_index()
    )
    g["score"] = sign * g["score"]
    return g


def _doc_lr(
    df_calib: pd.DataFrame, df_eval: pd.DataFrame, value_col: str
) -> pd.DataFrame:
    m = df_calib.loc[df_calib["is_member"], value_col].to_numpy()
    nm = df_calib.loc[~df_calib["is_member"], value_col].to_numpy()
    cal = LRCalibrator(member=m[np.isfinite(m)], nonmember=nm[np.isfinite(nm)], clip=50.0)
    chunk = df_eval.assign(log_lr=cal.per_chunk_log_lr(df_eval[value_col].to_numpy()))
    return (
        chunk.groupby("doc_id", sort=False)
        .agg(score=("log_lr", "sum"), is_member=("is_member", "first"))
        .reset_index()
    )


# ---------------------------------------------------------------------------
# Per-cell length curve: bin doc-level scores by chunk count, compute AUC + CI
# ---------------------------------------------------------------------------


def _length_curve_for_cell(
    doc_scores: pd.DataFrame, n_chunks_by_doc: pd.Series, cell_label: str
) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    df = doc_scores.merge(
        n_chunks_by_doc.rename("n_chunks").reset_index(), on="doc_id", how="inner"
    )
    rows = []
    for lo, hi, center in BINS:
        sub = df[(df["n_chunks"] >= lo) & (df["n_chunks"] <= hi)].dropna(subset=["score"])
        n_m = int(sub["is_member"].sum())
        n_nm = int((~sub["is_member"]).sum())
        if n_m < MIN_PER_SIDE or n_nm < MIN_PER_SIDE:
            log.warning("[%s] bin k≈%d (%d,%d) m=%d nm=%d < %d/side; SKIPPING",
                        cell_label, center, lo, hi, n_m, n_nm, MIN_PER_SIDE)
            continue
        y = sub["is_member"].astype(np.int8).to_numpy()
        s = sub["score"].to_numpy(dtype=np.float64)
        boot = bootstrap_auc(y, s, n_boot=N_BOOT, seed=SEED)
        rows.append({
            "cell": cell_label,
            "k_center": center,
            "k_bin_lo": lo,
            "k_bin_hi": hi,
            "n_member_docs": n_m,
            "n_nonmember_docs": n_nm,
            "auc": boot["auc"],
            "auc_ci_lo": boot["ci_lo"],
            "auc_ci_hi": boot["ci_hi"],
            "auc_boot_std": boot["boot_std"],
            "low_n_caveat": (n_m < 30) or (n_nm < 30),
        })
        log.info("[%s] k≈%d (%d,%d) m=%d nm=%d AUC=%.4f [%.4f, %.4f]",
                 cell_label, center, lo, hi, n_m, n_nm,
                 boot["auc"], boot["ci_lo"], boot["ci_hi"])
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------


CELL_STYLE = {
    # cell_label: (color, marker, label_for_legend)
    "vg_only / nll_mean / mean": (
        "steelblue", "s",
        "no reference  (vg_only / nll_mean / mean)",
    ),
    "vg_minus_llama3 / nll_mean / mean": (
        "darkgreen", "o",
        "cross-cutoff ref  (vg − llama3 / nll_mean / mean)",
    ),
    "vg_minus_llama3 / min_k_pct_plus_20 / lr_test": (
        "crimson", "*",
        "headline  (vg − llama3 / mk++ / lr_test)",
    ),
}


def _plot(curves: pd.DataFrame, bound: pd.DataFrame, out_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.0, 5.5))

    # Bound: dashed line, in the [1, 25] x-range.
    bound_sub = bound[bound["k"] <= 25]
    ax.plot(bound_sub["k"], bound_sub["auc_bound"],
            "b--", linewidth=2, alpha=0.75,
            label="theoretical group-DP bound on MI AUC (D1)")

    # Three empirical curves with errorbars + connecting line.
    plotted_in_range = curves[curves["k_center"] <= 25]
    for cell, (color, marker, label) in CELL_STYLE.items():
        sub = plotted_in_range[plotted_in_range["cell"] == cell].sort_values("k_center")
        if sub.empty:
            continue
        yerr = np.vstack([sub["auc"] - sub["auc_ci_lo"],
                          sub["auc_ci_hi"] - sub["auc"]])
        ax.errorbar(
            sub["k_center"], sub["auc"], yerr=yerr,
            fmt=marker + "-", color=color, markersize=10, capsize=4,
            linewidth=1.6, alpha=0.9, label=label,
        )
        # Annotate headline points only (avoid clutter)
        if cell.startswith("vg_minus_llama3 / min_k_pct_plus_20"):
            for _, r in sub.iterrows():
                ax.annotate(
                    f"{r['auc']:.3f}",
                    xy=(r["k_center"], r["auc"]),
                    xytext=(0, -15), textcoords="offset points",
                    ha="center", fontsize=8, color=color, fontweight="bold",
                )

    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1, label="chance (AUC = 0.5)")
    ax.axhline(0.95, color="orange", linestyle="--", linewidth=1, alpha=0.4,
               label="vacuous threshold (0.95)")

    ax.set_xscale("log")
    ax.set_xlim(1, 28)
    ax.set_ylim(0.45, 1.02)
    ax.set_xlabel("group size k (chunks per document)")
    ax.set_ylabel("doc-level MI AUC")
    ax.set_title(
        "Document-MI AUC vs theoretical bound — three empirical attacks on arxiv\n"
        "(95 % bootstrap CIs, doc-level resampling, eval split)",
        fontsize=11,
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9, framealpha=0.95)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = out_dir / f"gap_characterization.{ext}"
        fig.savefig(path, dpi=160 if ext == "png" else None)
        log.info("wrote %s", path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/p3_scores"))
    ap.add_argument("--bound", type=Path, default=Path("artifacts/option1/bound_curve.parquet"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = _load_arxiv()
    split = _make_split(df)
    df["eval_split"] = df["doc_id"].map(split)
    eval_df = df[df["eval_split"] == "eval"].reset_index(drop=True)
    calib_df = df[df["eval_split"] == "calibration"].reset_index(drop=True)
    log.info("split: %d calib chunks / %d eval chunks", len(calib_df), len(eval_df))
    n_chunks_by_doc = eval_df.groupby("doc_id").size()

    # Per-chunk values for each (signal, reference) pair on eval set.
    eval_df = eval_df.assign(
        v_nll_only=eval_df["nll_mean"],
        v_nll_l3=eval_df["nll_mean"] - eval_df["l3_nll_mean"],
        v_mkpp_l3=eval_df["min_k_pct_plus_20"] - eval_df["l3_min_k_pct_plus_20"],
    )
    calib_df = calib_df.assign(
        v_mkpp_l3=calib_df["min_k_pct_plus_20"] - calib_df["l3_min_k_pct_plus_20"],
    )

    # Build the three doc-level score tables.
    doc_a = _doc_mean(eval_df, "v_nll_only", sign=-1)         # nll_mean vg_only
    doc_b = _doc_mean(eval_df, "v_nll_l3", sign=-1)           # nll_mean vg_minus_llama3
    doc_c = _doc_lr(calib_df, eval_df, "v_mkpp_l3")           # mkpp lr_test vg_minus_llama3

    curves = pd.concat([
        _length_curve_for_cell(doc_a, n_chunks_by_doc, "vg_only / nll_mean / mean"),
        _length_curve_for_cell(doc_b, n_chunks_by_doc, "vg_minus_llama3 / nll_mean / mean"),
        _length_curve_for_cell(doc_c, n_chunks_by_doc, "vg_minus_llama3 / min_k_pct_plus_20 / lr_test"),
    ], ignore_index=True)

    parquet_path = args.out_dir / "length_curves_3way.parquet"
    curves.to_parquet(parquet_path, index=False)
    json_path = args.out_dir / "length_curves_3way.json"
    json_path.write_text(curves.to_json(orient="records", indent=2))
    log.info("wrote %s and %s (%d rows)", parquet_path, json_path, len(curves))

    bound = pd.read_parquet(args.bound)
    _plot(curves, bound, args.out_dir)

    # Stdout summary
    print()
    print("=" * 78)
    print("Gap-characterization curves (eval split, doc-level)")
    print("=" * 78)
    print(curves.to_string(index=False))


if __name__ == "__main__":
    main()
