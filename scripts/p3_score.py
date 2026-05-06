"""P3 — document-level aggregation, chunk-vs-doc AUC, length curve.

Conceptual core of the paper. Computes:
  1. Per-(signal, aggregator, domain, reference) AUC + low-FPR metrics
     with doc-level bootstrap CIs.
  2. Chunk-level vs doc-level AUC comparison on arxiv (framing decider).
  3. Length-stratified doc-level AUC for the headline.
  4. Pre-registered headline metric.

Outputs:
  artifacts/p3_scores/results.parquet            — long-form per cell
  artifacts/p3_scores/chunk_vs_doc.parquet       — arxiv chunk vs doc
  artifacts/p3_scores/length_curve.parquet       — for the headline plot
  artifacts/p3_scores/calibration_diagnostics.json
  artifacts/p3_scores/headline.json              — pre-registered metric
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from vgmia.aggregate import NON_LR_AGGREGATORS
from vgmia.calibrate import LRCalibrator
from vgmia.metrics import (
    auc as auc_fn,
    bootstrap_auc,
    bootstrap_paired_doc_chunk,
    log_auc,
    tpr_at_fpr,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("p3_score")


# ---------------------------------------------------------------------------
# Constants — config grid
# ---------------------------------------------------------------------------

SIGNALS = ["nll_mean", "min_k_pct_20", "min_k_pct_plus_20", "zlib_ratio"]
# Direction of "member-likeness": member texts have lower NLL (and the
# NLL-derived signals min_k_pct_20 and zlib_ratio); but min_k_pct_plus_20
# is a normalized log-prob, so member texts have HIGHER (less negative)
# values. The AUC convention we report is "+score = more member-like",
# which is enforced by multiplying the aggregator output by SIGN[signal].
# LR-test scores carry the sign by construction (member-vs-nonmember KDE
# labels), so SIGN is NOT applied to LR-test outputs.
SIGN = {
    "nll_mean": -1,
    "min_k_pct_20": -1,
    "min_k_pct_plus_20": +1,
    "zlib_ratio": -1,
}
REFERENCES = ["vg_only", "vg_minus_g2", "vg_minus_llama3"]
AGGREGATORS = ["mean", "min", "geometric_mean", "trimmed_mean", "lr_test"]
DOMAINS = ["arxiv", "github", "wiki"]

# Length-curve bins (doc chunk count). [1] and [2-4] will be empty given
# P1's 5k-token-min-doc rule but we keep them for posterity.
LEN_BINS = [
    ("[1]", 1, 1),
    ("[2-4]", 2, 4),
    ("[5-10]", 5, 10),
    ("[11-25]", 11, 25),
    ("[26-50]", 26, 50),
    ("[51-100]", 51, 100),
    ("[100+]", 101, 10**9),
]


# ---------------------------------------------------------------------------
# Loading / joining
# ---------------------------------------------------------------------------


def load_signals(signals_dir: Path) -> pd.DataFrame:
    def _concat(model: str) -> pd.DataFrame:
        d = signals_dir / model
        if not d.exists():
            return pd.DataFrame()
        return pd.concat(
            [pd.read_parquet(p) for p in sorted(d.glob("shard_*.parquet"))],
            ignore_index=True,
        )

    vg = _concat("vaultgemma")
    g2 = _concat("gemma2_2b")
    l3 = _concat("llama3_8b")
    if vg.empty:
        raise SystemExit("VaultGemma signals not found — run P2 first.")
    if g2.empty:
        log.warning("Gemma-2-2B signals not found — vg_minus_g2 cells will be NaN.")
    if l3.empty:
        log.warning("Llama-3-8B signals not found — vg_minus_llama3 cells will be NaN. Run P3.0.")

    g2 = g2.rename(columns={"nll_mean": "g2_nll_mean"})
    if not l3.empty:
        cols = {"nll_mean": "l3_nll_mean", "min_k_pct_plus_20": "l3_min_k_pct_plus_20"}
        l3 = l3.rename(columns={k: v for k, v in cols.items() if k in l3.columns})

    df = vg.merge(g2[["doc_id", "chunk_idx", "g2_nll_mean"]] if not g2.empty
                  else pd.DataFrame(columns=["doc_id", "chunk_idx", "g2_nll_mean"]),
                  on=["doc_id", "chunk_idx"], how="left")
    if not l3.empty:
        keep = [c for c in ["doc_id", "chunk_idx", "l3_nll_mean", "l3_min_k_pct_plus_20"]
                if c in l3.columns]
        df = df.merge(l3[keep], on=["doc_id", "chunk_idx"], how="left")
    else:
        df["l3_nll_mean"] = np.nan
        df["l3_min_k_pct_plus_20"] = np.nan
    return df


def attach_doc_meta(chunks_df: pd.DataFrame, corpus_dir: Path) -> pd.DataFrame:
    docs = pd.read_parquet(corpus_dir / "documents.parquet")
    docs = docs[["doc_id", "source", "split"]].copy()
    docs["is_member"] = docs["split"].isin(["member", "member_candidate"])
    out = chunks_df.merge(docs, on="doc_id", how="inner")
    return out


def make_eval_split(
    docs_df: pd.DataFrame, calibration_frac: float, seed: int
) -> pd.DataFrame:
    """Stratified 30%/70% calibration/eval split per (source, is_member).
    Disjointness is asserted at the doc-id level."""
    out = docs_df[["doc_id", "source", "is_member"]].drop_duplicates().copy()
    rng = np.random.default_rng(seed)
    assignment: dict[str, str] = {}
    for src in sorted(out["source"].unique()):
        for is_m in [True, False]:
            sub = out[(out["source"] == src) & (out["is_member"] == is_m)]
            ids = np.array(sub["doc_id"].tolist())
            perm = rng.permutation(len(ids))
            ids = ids[perm]
            n_calib = int(round(calibration_frac * len(ids)))
            for d in ids[:n_calib]:
                assignment[d] = "calibration"
            for d in ids[n_calib:]:
                assignment[d] = "eval"
    out["eval_split"] = out["doc_id"].map(assignment)
    # Disjointness assertion.
    calib_ids = set(out.loc[out["eval_split"] == "calibration", "doc_id"])
    eval_ids = set(out.loc[out["eval_split"] == "eval", "doc_id"])
    assert calib_ids.isdisjoint(eval_ids), "calibration and eval doc-ids overlap!"
    return out[["doc_id", "eval_split"]]


# ---------------------------------------------------------------------------
# Per-chunk value computation
# ---------------------------------------------------------------------------


def chunk_value(df: pd.DataFrame, signal: str, reference: str) -> pd.Series | None:
    """Per-chunk value for a (signal, reference) tuple. None if unavailable.

    Cross-signal subtraction is forbidden — vg_minus_llama3 of
    min_k_pct_plus_20 must use Llama-3's min_k_pct_plus_20 (extracted in
    P3.0), NOT Llama-3's nll_mean.
    """
    if signal not in df.columns:
        return None
    if reference == "vg_only":
        return df[signal]
    if reference == "vg_minus_g2":
        if signal != "nll_mean":
            return None  # only nll_mean available on Gemma-2-2B
        if "g2_nll_mean" not in df.columns or df["g2_nll_mean"].isna().all():
            return None
        return df[signal] - df["g2_nll_mean"]
    if reference == "vg_minus_llama3":
        if signal == "nll_mean":
            ref_col = "l3_nll_mean"
        elif signal == "min_k_pct_plus_20":
            ref_col = "l3_min_k_pct_plus_20"
        else:
            return None  # cross-signal subtraction blocked
        if ref_col not in df.columns or df[ref_col].isna().all():
            return None
        return df[signal] - df[ref_col]
    return None


# ---------------------------------------------------------------------------
# Doc-level scoring (non-LR aggregator)
# ---------------------------------------------------------------------------


def doc_scores_non_lr(
    chunks_eval: pd.DataFrame,
    value_col: str,
    aggregator: str,
    sign: int,
) -> pd.DataFrame:
    agg = NON_LR_AGGREGATORS[aggregator]
    rows = []
    for doc_id, grp in chunks_eval.groupby("doc_id", sort=False):
        v = grp[value_col].to_numpy(dtype=np.float64)
        if v.size == 0 or not np.isfinite(v).all():
            score = float("nan")
        else:
            score = sign * agg(v)
        rows.append((doc_id, score, bool(grp["is_member"].iloc[0])))
    return pd.DataFrame(rows, columns=["doc_id", "score", "is_member"])


def doc_scores_lr(
    chunks_calib: pd.DataFrame,
    chunks_eval: pd.DataFrame,
    value_col: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Returns (doc-scores, per-chunk-LR table, calibrator-diagnostics)."""
    member = chunks_calib.loc[chunks_calib["is_member"], value_col].to_numpy(dtype=np.float64)
    nonmember = chunks_calib.loc[~chunks_calib["is_member"], value_col].to_numpy(dtype=np.float64)
    member = member[np.isfinite(member)]
    nonmember = nonmember[np.isfinite(nonmember)]
    cal = LRCalibrator(member=member, nonmember=nonmember, clip=50.0)

    eval_vals = chunks_eval[value_col].to_numpy(dtype=np.float64)
    finite = np.isfinite(eval_vals)
    log_lr = np.full(eval_vals.shape, np.nan)
    log_lr[finite] = cal.per_chunk_log_lr(eval_vals[finite])
    chunk_table = chunks_eval.assign(log_lr=log_lr)

    rows = []
    for doc_id, grp in chunk_table.groupby("doc_id", sort=False):
        ll = grp["log_lr"].to_numpy()
        ll = ll[np.isfinite(ll)]
        score = float(ll.sum()) if ll.size > 0 else float("nan")
        rows.append((doc_id, score, bool(grp["is_member"].iloc[0])))
    doc_df = pd.DataFrame(rows, columns=["doc_id", "score", "is_member"])

    diags = {
        "n_calib_member_chunks": int(member.size),
        "n_calib_nonmember_chunks": int(nonmember.size),
        "bw_member": cal.bw_m,
        "bw_nonmember": cal.bw_nm,
        "density_integrals": cal.density_integrals(),
    }
    return doc_df, chunk_table, diags


# ---------------------------------------------------------------------------
# Metric extraction
# ---------------------------------------------------------------------------


def cell_metrics(doc_df: pd.DataFrame, n_boot: int, seed: int) -> dict:
    df = doc_df.dropna(subset=["score"])
    y = df["is_member"].astype(np.int8).to_numpy()
    s = df["score"].to_numpy(dtype=np.float64)
    if y.size == 0 or np.unique(y).size < 2:
        return {"auc": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan"),
                "tpr_at_fpr_001": float("nan"), "tpr_at_fpr_01": float("nan"),
                "log_auc": float("nan"), "n_member_docs": int((y == 1).sum()),
                "n_nonmember_docs": int((y == 0).sum())}
    boot = bootstrap_auc(y, s, n_boot=n_boot, seed=seed)
    return {
        "auc": boot["auc"],
        "ci_lo": boot["ci_lo"],
        "ci_hi": boot["ci_hi"],
        "tpr_at_fpr_001": tpr_at_fpr(y, s, 0.01),
        "tpr_at_fpr_01": tpr_at_fpr(y, s, 0.10),
        "log_auc": log_auc(y, s),
        "n_member_docs": int((y == 1).sum()),
        "n_nonmember_docs": int((y == 0).sum()),
    }


# ---------------------------------------------------------------------------
# Pre-registered cell flag
# ---------------------------------------------------------------------------


def is_headline(signal: str, aggregator: str, domain: str, reference: str,
                prereg: dict) -> bool:
    return (
        signal == prereg["signal"]
        and aggregator == prereg["aggregator"]
        and domain == prereg["domain"]
        and reference == ("vg_minus_" + prereg["reference"])
    )


# ---------------------------------------------------------------------------
# Main scoring loop
# ---------------------------------------------------------------------------


def score_all(
    chunks_df: pd.DataFrame,
    split_df: pd.DataFrame,
    n_boot: int,
    n_boot_headline: int,
    seed: int,
    prereg: dict,
) -> tuple[pd.DataFrame, dict]:
    full = chunks_df.merge(split_df, on="doc_id", how="left")
    rows: list[dict] = []
    diagnostics: dict = {}

    for domain in DOMAINS:
        df_d = full[full["source"] == domain]
        if df_d.empty:
            continue
        for signal in SIGNALS:
            for reference in REFERENCES:
                vals = chunk_value(df_d, signal, reference)
                if vals is None:
                    continue
                df_sr = df_d.assign(_v=vals).dropna(subset=["_v"])
                if df_sr.empty:
                    continue

                calib = df_sr[df_sr["eval_split"] == "calibration"]
                eval_ = df_sr[df_sr["eval_split"] == "eval"]
                if eval_.empty:
                    continue

                # Disjointness assertion at the chunk level: same set of
                # eval_split labels across calib/eval doc_ids.
                assert set(calib["doc_id"]).isdisjoint(set(eval_["doc_id"])), \
                    f"calib/eval doc-id overlap on {domain}/{signal}/{reference}"

                for agg in AGGREGATORS:
                    if agg == "lr_test":
                        if calib.empty:
                            continue
                        try:
                            doc_df, _chunks, diags = doc_scores_lr(
                                calib.rename(columns={"_v": "v"}),
                                eval_.rename(columns={"_v": "v"}),
                                value_col="v",
                            )
                        except ValueError as e:
                            log.warning("LR fit failed %s/%s/%s: %s",
                                        domain, signal, reference, e)
                            continue
                        diagnostics[f"{domain}/{signal}/{reference}/lr_test"] = diags
                    else:
                        doc_df = doc_scores_non_lr(
                            eval_.rename(columns={"_v": "v"}),
                            value_col="v",
                            aggregator=agg,
                            sign=SIGN[signal],
                        )
                    headline = is_headline(signal, agg, domain, reference, prereg)
                    boots = n_boot_headline if headline else n_boot
                    m = cell_metrics(doc_df, n_boot=boots, seed=seed)
                    rows.append({
                        "domain": domain,
                        "signal": signal,
                        "reference": reference,
                        "aggregator": agg,
                        **m,
                        "exploratory": not headline,
                        "headline": headline,
                    })

    return pd.DataFrame(rows), diagnostics


# ---------------------------------------------------------------------------
# Chunk-vs-doc comparison (arxiv only)
# ---------------------------------------------------------------------------


def chunk_vs_doc_arxiv(
    chunks_df: pd.DataFrame,
    split_df: pd.DataFrame,
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    full = chunks_df.merge(split_df, on="doc_id", how="left")
    df_d = full[full["source"] == "arxiv"]
    rows: list[dict] = []

    for signal in SIGNALS:
        for reference in REFERENCES:
            vals = chunk_value(df_d, signal, reference)
            if vals is None:
                continue
            df_sr = df_d.assign(_v=vals).dropna(subset=["_v"])
            calib = df_sr[df_sr["eval_split"] == "calibration"]
            eval_ = df_sr[df_sr["eval_split"] == "eval"]
            if eval_.empty:
                continue

            sign = SIGN[signal]
            # Per-chunk score (sign-flipped so + = member-like).
            eval_s = eval_.assign(chunk_score=sign * eval_["_v"])

            # ----------- chunk-level AUC (chunk-level resampling) ----------
            cy = eval_s["is_member"].astype(np.int8).to_numpy()
            cs = eval_s["chunk_score"].to_numpy(dtype=np.float64)
            chunk_boot = bootstrap_auc(cy, cs, n_boot=n_boot, seed=seed)

            # ----------- doc-level mean AUC (paired) -----------------------
            agg_mean = (
                eval_s.groupby("doc_id", sort=False)
                .agg(score=("chunk_score", "mean"),
                     is_member=("is_member", "first"))
                .reset_index()
            )
            doc_y = dict(zip(agg_mean["doc_id"], agg_mean["is_member"].astype(int)))
            doc_score = dict(zip(agg_mean["doc_id"], agg_mean["score"]))
            cy_by_doc, cs_by_doc = {}, {}
            for did, grp in eval_s.groupby("doc_id", sort=False):
                cy_by_doc[did] = grp["is_member"].astype(np.int8).to_numpy()
                cs_by_doc[did] = grp["chunk_score"].to_numpy(dtype=np.float64)
            paired = bootstrap_paired_doc_chunk(
                doc_ids=list(agg_mean["doc_id"]),
                doc_y=doc_y,
                doc_score=doc_score,
                chunk_y_by_doc=cy_by_doc,
                chunk_score_by_doc=cs_by_doc,
                n_boot=n_boot,
                seed=seed,
            )
            doc_mean_auc = auc_fn(agg_mean["is_member"].astype(int), agg_mean["score"])

            # ----------- doc-level lr_test AUC -----------------------------
            doc_lr_auc = float("nan")
            doc_lr_ci = (float("nan"), float("nan"))
            if not calib.empty:
                try:
                    doc_lr_df, _, _ = doc_scores_lr(
                        calib.rename(columns={"_v": "v"}),
                        eval_.rename(columns={"_v": "v"}),
                        value_col="v",
                    )
                    lr_clean = doc_lr_df.dropna(subset=["score"])
                    yy = lr_clean["is_member"].astype(int).to_numpy()
                    ss = lr_clean["score"].to_numpy(dtype=np.float64)
                    lr_boot = bootstrap_auc(yy, ss, n_boot=n_boot, seed=seed)
                    doc_lr_auc = lr_boot["auc"]
                    doc_lr_ci = (lr_boot["ci_lo"], lr_boot["ci_hi"])
                except ValueError:
                    pass

            rows.append({
                "signal": signal,
                "reference": reference,
                "n_eval_chunks": int(eval_s.shape[0]),
                "n_eval_docs": int(agg_mean.shape[0]),
                "chunk_auc": chunk_boot["auc"],
                "chunk_ci_lo": chunk_boot["ci_lo"],
                "chunk_ci_hi": chunk_boot["ci_hi"],
                "doc_mean_auc": float(doc_mean_auc),
                "doc_mean_ci_lo": paired["doc_ci"][0],
                "doc_mean_ci_hi": paired["doc_ci"][1],
                "delta_mean": float(doc_mean_auc) - chunk_boot["auc"],
                "delta_ci_lo": paired["delta_ci"][0],
                "delta_ci_hi": paired["delta_ci"][1],
                "doc_lr_auc": doc_lr_auc,
                "doc_lr_ci_lo": doc_lr_ci[0],
                "doc_lr_ci_hi": doc_lr_ci[1],
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Length-stratified curve (headline only)
# ---------------------------------------------------------------------------


def length_curve(
    chunks_df: pd.DataFrame,
    split_df: pd.DataFrame,
    prereg: dict,
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    full = chunks_df.merge(split_df, on="doc_id", how="left")
    domain = prereg["domain"]
    signal = prereg["signal"]
    reference = "vg_minus_" + prereg["reference"]
    df_d = full[full["source"] == domain]
    vals = chunk_value(df_d, signal, reference)
    if vals is None:
        return pd.DataFrame()
    df_sr = df_d.assign(_v=vals).dropna(subset=["_v"])
    calib = df_sr[df_sr["eval_split"] == "calibration"]
    eval_ = df_sr[df_sr["eval_split"] == "eval"]
    if eval_.empty or calib.empty:
        return pd.DataFrame()

    try:
        doc_lr_df, _, _ = doc_scores_lr(
            calib.rename(columns={"_v": "v"}),
            eval_.rename(columns={"_v": "v"}),
            value_col="v",
        )
    except ValueError:
        return pd.DataFrame()

    chunk_counts = (
        df_sr[df_sr["eval_split"] == "eval"]
        .groupby("doc_id")
        .size()
        .rename("n_chunks")
        .reset_index()
    )
    doc_lr_df = doc_lr_df.merge(chunk_counts, on="doc_id", how="left")

    rows = []
    for label, lo, hi in LEN_BINS:
        sub = doc_lr_df[(doc_lr_df["n_chunks"] >= lo) & (doc_lr_df["n_chunks"] <= hi)]
        sub = sub.dropna(subset=["score"])
        n = sub.shape[0]
        n_m = int(sub["is_member"].sum())
        n_nm = int((~sub["is_member"]).sum())
        if n == 0 or n_m == 0 or n_nm == 0:
            rows.append({"bin": label, "lo": lo, "hi": hi if hi < 10**8 else None,
                         "n_docs": n, "n_member_docs": n_m, "n_nonmember_docs": n_nm,
                         "auc": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")})
            continue
        boot = bootstrap_auc(
            sub["is_member"].astype(int).to_numpy(),
            sub["score"].to_numpy(dtype=np.float64),
            n_boot=n_boot, seed=seed,
        )
        rows.append({"bin": label, "lo": lo, "hi": hi if hi < 10**8 else None,
                     "n_docs": n, "n_member_docs": n_m, "n_nonmember_docs": n_nm,
                     "auc": boot["auc"], "ci_lo": boot["ci_lo"], "ci_hi": boot["ci_hi"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _apply_tier_d_filter(chunks: pd.DataFrame, tier_d_path: Path) -> pd.DataFrame:
    """Restrict arxiv members to the Tier-D high-confidence set; non-member
    side and non-arxiv domains pass through unchanged. Tier-B arxiv members
    that are NOT in Tier-D are DROPPED (not relabeled as non-members) so
    the non-member side remains the same well-defined post-cutoff arxiv
    population.
    """
    if not tier_d_path.exists():
        raise SystemExit(f"--membership-tier D requires {tier_d_path}; run scripts/p4_oracle.py first.")
    tier = pd.read_parquet(tier_d_path)[["doc_id", "is_tier_d_member"]]
    tier_d_ids = set(tier.loc[tier["is_tier_d_member"], "doc_id"])
    log.info("Tier-D members in arxiv: %d", len(tier_d_ids))
    keep = (
        (chunks["source"] != "arxiv")
        | ((chunks["source"] == "arxiv") & (~chunks["is_member"]))
        | ((chunks["source"] == "arxiv") & (chunks["is_member"])
           & (chunks["doc_id"].isin(tier_d_ids)))
    )
    out = chunks[keep].reset_index(drop=True)
    n_dropped = len(chunks) - len(out)
    log.info("Tier-D filter: kept %d / %d chunks (dropped %d Tier-B-not-Tier-D arxiv chunks)",
             len(out), len(chunks), n_dropped)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--signals-dir", type=Path, default=Path("artifacts/p2_signals"))
    ap.add_argument("--corpus-dir", type=Path, default=Path("artifacts/p1_corpus"))
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/p3_scores"))
    ap.add_argument("--prereg", type=Path, default=Path("configs/preregister.yaml"))
    ap.add_argument("--base-config", type=Path, default=Path("configs/base.yaml"))
    ap.add_argument("--membership-tier", choices=["B", "D"], default="B",
                    help="Tier-B (default) uses the P1 corpus split labels. "
                         "Tier-D restricts arxiv members to the high-confidence "
                         "Gemma-2-2B-memorized subset (P4 oracle output).")
    ap.add_argument("--tier-d-path", type=Path,
                    default=Path("artifacts/p4_oracle/memorization_scores.parquet"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    prereg = yaml.safe_load(args.prereg.read_text())
    base = yaml.safe_load(args.base_config.read_text())
    seed = int(prereg.get("split_seed", base.get("seed", 1337)))
    calib_frac = float(prereg.get("calibration_frac", 0.30))
    # Headline keeps the pre-registered n_boot; exploratory cells use a
    # lower count so the full grid stays under a few minutes wall time.
    # CI precision at n_boot=2000 is roughly 0.01 — adequate for ranking
    # exploratory cells but not for the headline number.
    n_boot_headline = int(prereg.get("bootstrap", {}).get("n_boot", 10_000))
    n_boot = 2000

    tier_suffix = "" if args.membership_tier == "B" else "_tier_d"

    log.info("Loading signals …")
    chunks = load_signals(args.signals_dir)
    log.info("Joined chunks: %d", len(chunks))
    chunks = attach_doc_meta(chunks, args.corpus_dir)
    log.info("After doc meta join: %d", len(chunks))

    if args.membership_tier == "D":
        chunks = _apply_tier_d_filter(chunks, args.tier_d_path)

    docs = chunks[["doc_id", "source", "is_member"]].drop_duplicates()
    split = make_eval_split(docs, calibration_frac=calib_frac, seed=seed)
    n_calib = int((split["eval_split"] == "calibration").sum())
    n_eval = int((split["eval_split"] == "eval").sum())
    log.info("Doc splits: calibration=%d eval=%d  (tier=%s)",
             n_calib, n_eval, args.membership_tier)

    # ---- 1. headline + per-cell scores --------------------------------
    log.info("Scoring all (signal, aggregator, domain, reference) cells …")
    results, diags = score_all(
        chunks, split, n_boot=n_boot, n_boot_headline=n_boot_headline,
        seed=seed, prereg=prereg,
    )
    results.to_parquet(args.out_dir / f"results{tier_suffix}.parquet", index=False)
    log.info("Wrote results%s.parquet (%d cells)", tier_suffix, len(results))

    # ---- 2. chunk-vs-doc -------------------------------------------------
    log.info("Computing chunk-vs-doc on arxiv …")
    cvd = chunk_vs_doc_arxiv(chunks, split, n_boot=n_boot, seed=seed)
    cvd.to_parquet(args.out_dir / f"chunk_vs_doc{tier_suffix}.parquet", index=False)
    log.info("Wrote chunk_vs_doc%s.parquet (%d rows)", tier_suffix, len(cvd))

    # ---- 3. length curve (headline only) ---------------------------------
    log.info("Computing length curve for headline …")
    lc = length_curve(chunks, split, prereg=prereg, n_boot=n_boot, seed=seed)
    if not lc.empty:
        lc.to_parquet(args.out_dir / f"length_curve{tier_suffix}.parquet", index=False)
        log.info("Wrote length_curve%s.parquet (%d bins)", tier_suffix, len(lc))

    # ---- 4. headline.json ------------------------------------------------
    headline = results[results["headline"]].copy()
    if headline.empty:
        log.error("No headline cell found in results — pre-registration mismatch?")
    headline_dict = headline.iloc[0].to_dict() if not headline.empty else {}
    (args.out_dir / f"headline{tier_suffix}.json").write_text(
        json.dumps(
            {"prereg": prereg, "membership_tier": args.membership_tier,
             "headline": headline_dict},
            indent=2, default=str,
        )
    )

    # ---- 5. calibration diagnostics --------------------------------------
    (args.out_dir / f"calibration_diagnostics{tier_suffix}.json").write_text(
        json.dumps(diags, indent=2)
    )

    # ---- 6. stdout summary ----------------------------------------------
    print()
    print("=" * 78)
    print("P3 SUMMARY — Document MIA, VaultGemma vs ref")
    print("=" * 78)
    if not headline.empty:
        h = headline.iloc[0]
        print(
            f"Headline : {prereg['domain']} / {prereg['signal']} / "
            f"vg_minus_{prereg['reference']} / {prereg['aggregator']}"
        )
        print(
            f"           AUC = {h['auc']:.4f} "
            f"[{h['ci_lo']:.4f}, {h['ci_hi']:.4f}]   "
            f"(n_m={h['n_member_docs']}, n_nm={h['n_nonmember_docs']})"
        )
        print(
            f"           TPR@FPR=1% = {h['tpr_at_fpr_001']:.3f}    "
            f"TPR@FPR=10% = {h['tpr_at_fpr_01']:.3f}    "
            f"log-AUC = {h['log_auc']:.3f}"
        )

    # Chunk-vs-doc — surface headline signal/reference row
    if not cvd.empty:
        h_sig = prereg["signal"]
        h_ref = "vg_minus_" + prereg["reference"]
        m = cvd[(cvd["signal"] == h_sig) & (cvd["reference"] == h_ref)]
        if not m.empty:
            r = m.iloc[0]
            print()
            print("Chunk-vs-Doc (headline signal/reference, mean aggregator)")
            print(
                f"  chunk-level AUC = {r['chunk_auc']:.4f} "
                f"[{r['chunk_ci_lo']:.4f}, {r['chunk_ci_hi']:.4f}]"
            )
            print(
                f"  doc-level (mean) AUC = {r['doc_mean_auc']:.4f} "
                f"[{r['doc_mean_ci_lo']:.4f}, {r['doc_mean_ci_hi']:.4f}]"
            )
            print(
                f"  delta (doc - chunk) = {r['delta_mean']:+.4f} "
                f"[{r['delta_ci_lo']:+.4f}, {r['delta_ci_hi']:+.4f}]"
            )
            if not np.isnan(r["doc_lr_auc"]):
                print(
                    f"  doc-level (lr_test) AUC = {r['doc_lr_auc']:.4f} "
                    f"[{r['doc_lr_ci_lo']:.4f}, {r['doc_lr_ci_hi']:.4f}]"
                )

    # Length curve
    if not lc.empty:
        print()
        print("Length-stratified AUC (headline cell)")
        print(f"  {'bin':<10} {'n_docs':>8} {'n_m':>5} {'n_nm':>5} "
              f"{'auc':>8}  {'ci':>22}")
        for _, r in lc.iterrows():
            ci_str = (f"[{r['ci_lo']:.3f}, {r['ci_hi']:.3f}]"
                      if not np.isnan(r["ci_lo"]) else "(empty)")
            auc_str = f"{r['auc']:.3f}" if not np.isnan(r["auc"]) else " N/A "
            print(f"  {r['bin']:<10} {int(r['n_docs']):>8d} "
                  f"{int(r['n_member_docs']):>5d} {int(r['n_nonmember_docs']):>5d} "
                  f"{auc_str:>8}  {ci_str:>22}")
    print("=" * 78)


if __name__ == "__main__":
    main()
