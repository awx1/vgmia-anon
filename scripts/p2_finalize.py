"""P2 finalizer: load both models' shards, run sanity gates, write the
cross-model manifest.

Sanity checks per spec:
  1. VaultGemma nll_mean distribution > Gemma-2-2B's on the same chunks
     (DP hurts fit AND oracle is bigger). If reversed, suspect tokenizer
     mismatch or weight load bug.
  2. Min-K%-20 >= nll_mean per chunk (we take the highest-NLL tokens, so
     their mean must be >= overall mean). NB: the spec phrasing said "<"
     which is the opposite of what the standard Min-K%-Prob attack does;
     we report the empirical relationship and flag if our values invert
     the expected direction.
  3. zlib_ratio finite and positive for all chunks.

Also produces a 100-chunk diagnostic preview and per-signal value ranges.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

P2_DIR = Path("artifacts/p2_signals")
P1_DOCS = Path("artifacts/p1_corpus/documents.parquet")


def _load_model_shards(model_dir: Path) -> pd.DataFrame:
    parts = []
    for shard in sorted(model_dir.glob("shard_*.parquet")):
        parts.append(pq.read_table(shard).to_pandas())
    if not parts:
        raise FileNotFoundError(f"no shards found in {model_dir}")
    df = pd.concat(parts, ignore_index=True)
    return df


def _load_run_stats(model_dir: Path) -> dict:
    p = model_dir / "run_stats.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _signal_summary(series: pd.Series) -> dict:
    return {
        "n": int(series.notna().sum()),
        "n_nan": int(series.isna().sum()),
        "n_inf": int(np.isinf(series.fillna(0)).sum()),
        "min": float(series.min()),
        "max": float(series.max()),
        "mean": float(series.mean()),
        "std": float(series.std()),
        "p10": float(series.quantile(0.10)),
        "p50": float(series.quantile(0.50)),
        "p90": float(series.quantile(0.90)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p2-dir", default=str(P2_DIR))
    ap.add_argument("--p1-docs", default=str(P1_DOCS))
    args = ap.parse_args()

    p2 = Path(args.p2_dir)
    target_dir = p2 / "vaultgemma"
    oracle_dir = p2 / "gemma2_2b"

    target = _load_model_shards(target_dir)
    oracle = _load_model_shards(oracle_dir)

    # Join target+oracle on (doc_id, chunk_idx).
    merged = target.merge(
        oracle[["doc_id", "chunk_idx", "nll_mean"]].rename(columns={"nll_mean": "ref_nll_mean"}),
        on=["doc_id", "chunk_idx"], how="inner",
    )
    # Bring in source/split from P1 documents for stratification.
    docs = pq.read_table(args.p1_docs, columns=["doc_id", "source", "split"]).to_pandas()
    merged = merged.merge(docs, on="doc_id", how="left")

    # ----- sanity gates -----
    fails: list[str] = []

    # (1) VaultGemma nll_mean > Gemma-2-2B's per-chunk (DP + smaller model).
    diff = merged["nll_mean"] - merged["ref_nll_mean"]
    pct_higher = float((diff > 0).mean())
    g1 = {
        "vaultgemma_minus_oracle_mean": float(diff.mean()),
        "frac_chunks_vaultgemma_higher": pct_higher,
        "expected": ">= 0.7 of chunks have VaultGemma > oracle",
        "ok": pct_higher >= 0.7,
    }
    if not g1["ok"]:
        fails.append(
            f"sanity#1: only {pct_higher:.2%} of chunks have VaultGemma > oracle "
            f"(expected >= 70%) — suspect tokenizer or weight-load bug"
        )

    # (2) Min-K%-20 >= nll_mean per chunk (we take the worst-20% tokens).
    g2_diff = merged["min_k_pct_20"] - merged["nll_mean"]
    g2_ok_chunks = float((g2_diff >= -1e-6).mean())
    g2 = {
        "min_k_minus_nll_mean__chunkwise_mean": float(g2_diff.mean()),
        "frac_chunks_satisfying_min_k_geq_mean": g2_ok_chunks,
        "expected": "= 1.0 (Min-K%-20 is the mean of worst tokens)",
        "ok": g2_ok_chunks > 0.999,
    }
    if not g2["ok"]:
        fails.append(
            f"sanity#2: only {g2_ok_chunks:.4f} of chunks have min_k_pct_20 >= nll_mean "
            f"(expected 1.0); per-token NLL math may be wrong"
        )

    # (3) zlib_ratio finite and positive everywhere.
    z = merged["zlib_ratio"]
    z_bad = (~np.isfinite(z)) | (z <= 0)
    g3 = {
        "n_bad": int(z_bad.sum()),
        "min": float(z.min()),
        "max": float(z.max()),
        "ok": int(z_bad.sum()) == 0,
    }
    if not g3["ok"]:
        fails.append(f"sanity#3: {g3['n_bad']} chunks have non-finite or non-positive zlib_ratio")

    sanity_ok = not fails

    # ----- per-signal ranges (target model) -----
    ranges_target = {
        c: _signal_summary(merged[c])
        for c in ["nll_mean", "min_k_pct_20", "min_k_pct_plus_20", "zlib_ratio"]
    }
    ranges_oracle = {"nll_mean": _signal_summary(merged["ref_nll_mean"])}

    # ----- member-vs-nonmember stratified means (sneak peek; P3 owns the AUC) -----
    by_split = merged.groupby(["source", "split"]).agg(
        n_chunks=("nll_mean", "size"),
        target_nll_mean=("nll_mean", "mean"),
        oracle_nll_mean=("ref_nll_mean", "mean"),
        min_k_pct_20=("min_k_pct_20", "mean"),
        min_k_pct_plus_20=("min_k_pct_plus_20", "mean"),
        zlib_ratio=("zlib_ratio", "mean"),
    ).round(4)
    stratified = {}
    for (src, sp), row in by_split.iterrows():
        stratified.setdefault(src, {})[sp] = row.to_dict()

    # ----- run stats -----
    target_run = _load_run_stats(target_dir)
    oracle_run = _load_run_stats(oracle_dir)
    total_gpu_seconds = (
        float(target_run.get("stats", {}).get("wall_seconds", 0.0))
        + float(oracle_run.get("stats", {}).get("wall_seconds", 0.0))
    )

    # ----- 100-chunk diagnostic preview (random, seeded) -----
    preview = (
        merged[["doc_id", "chunk_idx", "source", "split", "nll_mean",
                "min_k_pct_20", "min_k_pct_plus_20", "zlib_ratio", "ref_nll_mean"]]
        .sample(n=min(100, len(merged)), random_state=1337)
        .round(4)
        .to_dict(orient="records")
    )
    (p2 / "preview_100.json").write_text(json.dumps(preview, indent=2))

    manifest = {
        "phase": "P2",
        "models": {
            "target": {"name": "google/vaultgemma-1b", "run_stats": target_run},
            "oracle": {"name": "google/gemma-2-2b", "run_stats": oracle_run},
        },
        "total_chunks_processed": int(len(merged)),
        "total_gpu_seconds": round(total_gpu_seconds, 2),
        "total_gpu_hours": round(total_gpu_seconds / 3600.0, 4),
        "sanity_ok": sanity_ok,
        "sanity_failures": fails,
        "sanity_details": {
            "vaultgemma_vs_oracle_nll": g1,
            "min_k_pct_vs_nll_mean": g2,
            "zlib_ratio_finite_positive": g3,
        },
        "signal_ranges": {
            "target": ranges_target,
            "oracle": ranges_oracle,
        },
        "stratified_means": stratified,
        "outputs": {
            "shards_target": str(target_dir),
            "shards_oracle": str(oracle_dir),
            "preview_100": str(p2 / "preview_100.json"),
        },
    }

    out = p2 / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(json.dumps({
        "manifest": str(out),
        "total_chunks": int(len(merged)),
        "total_gpu_minutes": round(total_gpu_seconds / 60.0, 1),
        "sanity_ok": sanity_ok,
        "sanity_failures": fails,
        "headline_member_vs_nonmember_target_nll": {
            src: {sp: float(by_split.loc[(src, sp), "target_nll_mean"])
                  for sp in ["member_candidate", "nonmember"]
                  if (src, sp) in by_split.index}
            for src in by_split.index.get_level_values(0).unique()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
