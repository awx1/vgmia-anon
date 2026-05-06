"""
P2.5 — Pre-P3 diagnostics on existing P2 signals.

Three checks, in order:
  (1) ref_diff (vg_nll - gemma2_nll) member vs. non-member gap per domain.
      If raw vg_nll gap survives ref-diff subtraction, signal is
      VaultGemma-specific (membership-like). If it collapses, raw gap is
      distribution shift between pre- and post-cutoff data.

  (2) Wiki N audit — count surviving wiki members and non-members at the
      chunk level and document level. Identify where the corpus shrank.

  (3) Length-stratified arxiv gap — bin by document chunk count, report
      member vs. non-member NLL (and ref_diff) per bin. If gap concentrates
      in long-document bins, document-length aggregation is the source of
      signal, which is exactly the paper's hypothesis.

No GPU. Pure pandas. Run from project root:

    python scripts/p2_5_diagnostics.py \\
        --signals-dir artifacts/p2_signals \\
        --corpus-dir artifacts/p1_corpus \\
        --out artifacts/p2_5_diagnostics.json
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("p2_5")


def load_signals(signals_dir: Path) -> pd.DataFrame:
    """Join VaultGemma and Gemma-2-2B per-chunk signals on (doc_id, chunk_idx)."""
    vg_shards = sorted((signals_dir / "vaultgemma").glob("shard_*.parquet"))
    g2_shards = sorted((signals_dir / "gemma2_2b").glob("shard_*.parquet"))
    if not vg_shards or not g2_shards:
        raise FileNotFoundError(f"No shards found under {signals_dir}")

    vg = pd.concat([pd.read_parquet(p) for p in vg_shards], ignore_index=True)
    g2 = pd.concat([pd.read_parquet(p) for p in g2_shards], ignore_index=True)

    log.info("VaultGemma shards: %d rows, columns: %s", len(vg), list(vg.columns))
    log.info("Gemma-2-2B shards: %d rows, columns: %s", len(g2), list(g2.columns))

    g2_renamed = g2.rename(columns={"nll_mean": "ref_nll_mean"})[
        ["doc_id", "chunk_idx", "ref_nll_mean"]
    ]
    df = vg.merge(g2_renamed, on=["doc_id", "chunk_idx"], how="inner", validate="one_to_one")
    df["ref_diff"] = df["nll_mean"] - df["ref_nll_mean"]

    if len(df) != len(vg):
        log.warning(
            "Join shrank rows: vg=%d, joined=%d (likely missing g2 chunks)",
            len(vg),
            len(df),
        )
    return df


def load_corpus(corpus_dir: Path) -> pd.DataFrame:
    """Load document-level metadata to attach domain and split labels."""
    docs = pd.read_parquet(corpus_dir / "documents.parquet")
    needed = {"doc_id", "source", "split", "n_tokens"}
    missing = needed - set(docs.columns)
    if missing:
        raise ValueError(f"documents.parquet missing columns: {missing}")
    log.info("Loaded %d documents", len(docs))
    return docs[list(needed)]


def attach_doc_meta(signals: pd.DataFrame, docs: pd.DataFrame) -> pd.DataFrame:
    df = signals.merge(docs, on="doc_id", how="left", validate="many_to_one")
    if df["source"].isna().any():
        n_orphan = int(df["source"].isna().sum())
        log.warning("%d signal rows have no matching document; dropping", n_orphan)
        df = df.dropna(subset=["source"])

    # Normalize the split label to is_member ∈ {True, False}.
    member_labels = {"member_candidate", "member"}
    nonmember_labels = {"nonmember", "non_member", "non-member"}
    df["is_member"] = df["split"].map(
        lambda s: True if s in member_labels else (False if s in nonmember_labels else None)
    )
    if df["is_member"].isna().any():
        unknown = df[df["is_member"].isna()]["split"].unique().tolist()
        raise ValueError(f"Unknown split labels: {unknown}")
    return df


def gap_stats(values: np.ndarray) -> dict:
    """Mean, std, n, std-error-of-the-mean."""
    values = np.asarray(values, dtype=np.float64)
    n = int(values.size)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "std": float("nan"), "sem": float("nan")}
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if n > 1 else 0.0
    sem = std / np.sqrt(n) if n > 1 else 0.0
    return {"n": n, "mean": mean, "std": std, "sem": sem}


def member_vs_nonmember(
    df: pd.DataFrame, signal_col: str, group_col: str = "source"
) -> pd.DataFrame:
    """Per-group member vs. non-member stats and gap (member - nonmember)."""
    rows = []
    for group, sub in df.groupby(group_col):
        m = sub.loc[sub["is_member"], signal_col].to_numpy()
        nm = sub.loc[~sub["is_member"], signal_col].to_numpy()
        m_stats = gap_stats(m)
        nm_stats = gap_stats(nm)
        # SEM of difference of independent means.
        gap = m_stats["mean"] - nm_stats["mean"]
        gap_sem = float(np.sqrt(m_stats["sem"] ** 2 + nm_stats["sem"] ** 2))
        # Approximate z-score on the gap (chunk-level, NOT a final p-value;
        # chunks within a doc are correlated. Use only as a directional sanity
        # check, not for reporting.)
        z = gap / gap_sem if gap_sem > 0 else float("nan")
        rows.append(
            {
                "group": group,
                "signal": signal_col,
                "n_member": m_stats["n"],
                "n_nonmember": nm_stats["n"],
                "mean_member": m_stats["mean"],
                "mean_nonmember": nm_stats["mean"],
                "gap": gap,
                "gap_sem": gap_sem,
                "approx_z": z,
            }
        )
    return pd.DataFrame(rows)


def length_stratified(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """Bin documents in `source` by chunk count, report per-bin gaps."""
    sub = df[df["source"] == source].copy()
    if sub.empty:
        return pd.DataFrame()

    # Compute chunk counts per document, then assign each chunk its doc's bin.
    chunk_counts = sub.groupby("doc_id").size().rename("doc_n_chunks")
    sub = sub.merge(chunk_counts, on="doc_id", how="left")

    bins = [0, 1, 4, 10, 25, 50, 100, np.inf]
    labels = ["1", "2-4", "5-10", "11-25", "26-50", "51-100", "100+"]
    sub["chunk_bin"] = pd.cut(sub["doc_n_chunks"], bins=bins, labels=labels, right=True)

    rows = []
    for label in labels:
        bsub = sub[sub["chunk_bin"] == label]
        if bsub.empty:
            continue
        for signal_col in ["nll_mean", "ref_diff"]:
            m = bsub.loc[bsub["is_member"], signal_col].to_numpy()
            nm = bsub.loc[~bsub["is_member"], signal_col].to_numpy()
            m_s = gap_stats(m)
            nm_s = gap_stats(nm)
            rows.append(
                {
                    "source": source,
                    "chunk_bin": label,
                    "signal": signal_col,
                    "n_member_chunks": m_s["n"],
                    "n_nonmember_chunks": nm_s["n"],
                    "n_member_docs": int(
                        bsub.loc[bsub["is_member"], "doc_id"].nunique()
                    ),
                    "n_nonmember_docs": int(
                        bsub.loc[~bsub["is_member"], "doc_id"].nunique()
                    ),
                    "mean_member": m_s["mean"],
                    "mean_nonmember": nm_s["mean"],
                    "gap": m_s["mean"] - nm_s["mean"],
                }
            )
    return pd.DataFrame(rows)


def wiki_audit(signals: pd.DataFrame, docs: pd.DataFrame) -> dict:
    """Where did wiki shrink? Trace from corpus -> chunked signals."""
    out = {}
    for split_name, split_label in [("member_candidate", True), ("nonmember", False)]:
        wiki_docs = docs[(docs["source"] == "wiki") & (docs["split"] == split_name)]
        wiki_docs_in_signals = signals[
            (signals["source"] == "wiki") & (signals["is_member"] == split_label)
        ]
        out[split_name] = {
            "n_docs_in_corpus": int(len(wiki_docs)),
            "n_docs_in_signals": int(wiki_docs_in_signals["doc_id"].nunique()),
            "n_chunks_in_signals": int(len(wiki_docs_in_signals)),
            "doc_token_p10_p50_p90": (
                [
                    float(np.percentile(wiki_docs["n_tokens"], p))
                    for p in (10, 50, 90)
                ]
                if len(wiki_docs)
                else None
            ),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--signals-dir", type=Path, default=Path("artifacts/p2_signals"))
    ap.add_argument("--corpus-dir", type=Path, default=Path("artifacts/p1_corpus"))
    ap.add_argument(
        "--out", type=Path, default=Path("artifacts/p2_5_diagnostics.json")
    )
    args = ap.parse_args()

    signals = load_signals(args.signals_dir)
    docs = load_corpus(args.corpus_dir)
    df = attach_doc_meta(signals, docs)

    # Check 1: ref-diff vs raw NLL gap, per domain.
    log.info("=== Check 1: raw nll_mean and ref_diff gaps per domain ===")
    raw = member_vs_nonmember(df, "nll_mean")
    refd = member_vs_nonmember(df, "ref_diff")
    log.info("\nRaw vg_nll member vs. non-member:\n%s", raw.to_string(index=False))
    log.info("\nref_diff (vg - gemma2) member vs. non-member:\n%s", refd.to_string(index=False))

    # Check 2: wiki audit.
    log.info("=== Check 2: wiki audit ===")
    wiki = wiki_audit(df, docs)
    log.info(json.dumps(wiki, indent=2))

    # Check 3: arxiv length-stratified gap.
    log.info("=== Check 3: arxiv length-stratified gap ===")
    arxiv_strat = length_stratified(df, "arxiv")
    log.info("\n%s", arxiv_strat.to_string(index=False))

    # Persist a structured artifact for downstream reference / paper appendix.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "raw_nll_gap": raw.to_dict(orient="records"),
        "ref_diff_gap": refd.to_dict(orient="records"),
        "wiki_audit": wiki,
        "arxiv_length_stratified": arxiv_strat.to_dict(orient="records"),
    }
    args.out.write_text(json.dumps(payload, indent=2, default=str))
    log.info("Wrote %s", args.out)

    # Decision summary.
    print("\n" + "=" * 70)
    print("DECISION SUMMARY")
    print("=" * 70)
    for _, row in refd.iterrows():
        verdict = (
            "MEMBERSHIP-LIKE" if row["gap"] < -0.02 else
            "NULL" if abs(row["gap"]) < 0.02 else
            "REVERSED (suspicious)"
        )
        print(
            f"  {row['group']:8s} ref_diff gap = {row['gap']:+.3f} nats "
            f"(SEM {row['gap_sem']:.3f}, z≈{row['approx_z']:+.1f})  → {verdict}"
        )
    wiki_n_member = wiki["member_candidate"]["n_docs_in_signals"]
    wiki_n_nonmember = wiki["nonmember"]["n_docs_in_signals"]
    print(
        f"\n  wiki documents reaching P2: members={wiki_n_member}, "
        f"non-members={wiki_n_nonmember}"
    )
    print(
        "  → if either < 100, fix P1 before P3 (or drop wiki and proceed with 2 domains)"
    )

    if not arxiv_strat.empty:
        print("\n  arxiv length stratification (ref_diff gap):")
        for _, r in arxiv_strat[arxiv_strat["signal"] == "ref_diff"].iterrows():
            print(
                f"    bin {r['chunk_bin']:>6s}: gap={r['gap']:+.3f} "
                f"(N_m_docs={r['n_member_docs']}, N_nm_docs={r['n_nonmember_docs']})"
            )


if __name__ == "__main__":
    main()
