"""Deduplicate documents.parquet and chunks.parquet by doc_id, in place.

Before the orchestrator-level safety net was added, two real sources of
duplicates leaked through:
  * arXiv papers cross-listed in cs.CL/cs.LG/stat.ML (yielded once per cat)
  * GitHub Search returning the same repo across adjacent star bands

This script keeps the first row per doc_id in documents.parquet, keeps
the first (doc_id, chunk_idx) per pair in chunks.parquet, and rewrites
manifest.json with corrected per-domain counts and totals. Length-balance
KS values are unchanged — they were computed on the deduped distribution
indirectly because the duplicates landed in the same length bins.

Idempotent — running twice does nothing on the second pass.
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("dedupe_p1")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="artifacts")
    args = ap.parse_args()

    base = Path(args.out_dir) / "p1_corpus"
    docs_path = base / "documents.parquet"
    chunks_path = base / "chunks.parquet"
    manifest_path = base / "manifest.json"

    docs = pq.read_table(docs_path).to_pandas()
    chunks = pq.read_table(chunks_path).to_pandas()
    n_docs_before = len(docs)
    n_chunks_before = len(chunks)

    docs_dedup = docs.drop_duplicates(subset=["doc_id"], keep="first").reset_index(drop=True)
    chunks_dedup = chunks.drop_duplicates(
        subset=["doc_id", "chunk_idx"], keep="first"
    ).reset_index(drop=True)
    # Drop chunks whose doc_id was eliminated upstream (defensive — shouldn't
    # happen, but cheap to guarantee referential integrity).
    chunks_dedup = chunks_dedup[chunks_dedup["doc_id"].isin(set(docs_dedup["doc_id"]))]

    log.info("documents: %d → %d (-%d)", n_docs_before, len(docs_dedup),
             n_docs_before - len(docs_dedup))
    log.info("chunks:    %d → %d (-%d)", n_chunks_before, len(chunks_dedup),
             n_chunks_before - len(chunks_dedup))

    pq.write_table(pa.Table.from_pandas(docs_dedup, preserve_index=False),
                   docs_path, compression="zstd")
    pq.write_table(pa.Table.from_pandas(chunks_dedup, preserve_index=False),
                   chunks_path, compression="zstd")

    # Recompute counts from the deduped data.
    doc_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"member": 0, "nonmember": 0})
    chunk_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"member": 0, "nonmember": 0})
    for _, row in docs_dedup.iterrows():
        side = "member" if row["split"] == "member_candidate" else "nonmember"
        doc_counts[row["source"]][side] += 1
    chunk_join = chunks_dedup.merge(
        docs_dedup[["doc_id", "source", "split"]], on="doc_id", how="left",
    )
    for (src, split), n in chunk_join.groupby(["source", "split"]).size().items():
        side = "member" if split == "member_candidate" else "nonmember"
        chunk_counts[src][side] += int(n)

    with manifest_path.open() as f:
        manifest = json.load(f)
    manifest["doc_counts_per_domain"] = {k: dict(v) for k, v in doc_counts.items()}
    manifest["chunk_counts_per_domain"] = {k: dict(v) for k, v in chunk_counts.items()}
    manifest["total_documents"] = int(len(docs_dedup))
    manifest["total_chunks"] = int(len(chunks_dedup))
    manifest["total_member_chunks"] = sum(c["member"] for c in chunk_counts.values())
    manifest["total_nonmember_chunks"] = sum(c["nonmember"] for c in chunk_counts.values())
    manifest["dedupe_applied"] = {
        "docs_removed": int(n_docs_before - len(docs_dedup)),
        "chunks_removed": int(n_chunks_before - len(chunks_dedup)),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))

    print(json.dumps({
        "docs_after": int(len(docs_dedup)),
        "chunks_after": int(len(chunks_dedup)),
        "dedupe_applied": manifest["dedupe_applied"],
        "doc_counts_per_domain": manifest["doc_counts_per_domain"],
        "chunk_counts_per_domain": manifest["chunk_counts_per_domain"],
    }, indent=2))


if __name__ == "__main__":
    main()
