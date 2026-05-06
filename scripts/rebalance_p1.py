"""Re-balance documents.parquet + chunks.parquet by length after dedupe.

Dedupe can break the per-domain member/nonmember balance — duplicates
landed asymmetrically across splits. This script reads the deduped
parquets, re-applies the same length-bin stratified balancer used during
the original P1 run, rewrites both parquets to contain only the balanced
subset, and refreshes manifest.json (counts, KS pre/post, sanity).

The token-length distributions and the underlying parquet text are not
modified — we only choose which doc_ids to keep.

Idempotent — re-running picks the same balanced set deterministically
because the RNG is seeded from the config.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from vgmia.corpus.filter import balance_by_length, ks_statistic

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("rebalance_p1")


def _deep_merge(base: Any, overlay: Any) -> Any:
    if isinstance(base, dict) and isinstance(overlay, dict):
        out = dict(base)
        for k, v in overlay.items():
            out[k] = _deep_merge(base.get(k), v) if k in base else v
        return out
    return overlay if overlay is not None else base


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, action="append")
    ap.add_argument("--out-dir", default="artifacts")
    args = ap.parse_args()

    cfg: dict[str, Any] = {}
    for p in args.config:
        with open(p) as f:
            cfg = _deep_merge(cfg, yaml.safe_load(f))
    p1 = cfg["p1_corpus"]
    rng = random.Random(cfg["seed"])
    ks_global = p1["ks_max"]
    ks_per = {src: dc["ks_max"] for src, dc in p1["domains"].items() if "ks_max" in dc}

    base = Path(args.out_dir) / "p1_corpus"
    docs_path = base / "documents.parquet"
    chunks_path = base / "chunks.parquet"
    manifest_path = base / "manifest.json"

    docs = pq.read_table(docs_path).to_pandas()
    chunks = pq.read_table(chunks_path).to_pandas()

    keep_ids: set[str] = set()
    ks_report: dict[str, dict[str, float]] = {}

    for src in sorted(docs["source"].unique()):
        sub = docs[docs["source"] == src]
        m = [(row["doc_id"], int(row["n_tokens"])) for _, row in sub.iterrows()
             if row["split"] == "member_candidate"]
        nm = [(row["doc_id"], int(row["n_tokens"])) for _, row in sub.iterrows()
              if row["split"] == "nonmember"]
        ks_pre = ks_statistic([n for _, n in m], [n for _, n in nm])

        items = m + nm
        splits = ["member_candidate"] * len(m) + ["nonmember"] * len(nm)
        balanced = balance_by_length(items, splits, rng=rng)
        kept = {doc_id for doc_id, _ in balanced}
        keep_ids |= kept

        m_lens_post = [n for d, n in balanced if d in {x for x, _ in m}]
        nm_lens_post = [n for d, n in balanced if d in {x for x, _ in nm}]
        ks_post = ks_statistic(m_lens_post, nm_lens_post)
        ks_max = ks_per.get(src, ks_global)
        ks_report[src] = {
            "ks_pre": ks_pre, "ks_post": ks_post, "ks_max": ks_max,
            "n_members_pre": len(m), "n_nonmembers_pre": len(nm),
            "n_members_post": len(m_lens_post), "n_nonmembers_post": len(nm_lens_post),
            "ok": ks_post < ks_max,
        }
        log.info(
            "%s: KS pre=%.3f post=%.3f (max=%.2f)  m %d→%d  nm %d→%d",
            src, ks_pre, ks_post, ks_max,
            len(m), len(m_lens_post), len(nm), len(nm_lens_post),
        )

    docs_kept = docs[docs["doc_id"].isin(keep_ids)].reset_index(drop=True)
    chunks_kept = chunks[chunks["doc_id"].isin(keep_ids)].reset_index(drop=True)
    log.info("docs:   %d → %d", len(docs), len(docs_kept))
    log.info("chunks: %d → %d", len(chunks), len(chunks_kept))

    pq.write_table(pa.Table.from_pandas(docs_kept, preserve_index=False),
                   docs_path, compression="zstd")
    pq.write_table(pa.Table.from_pandas(chunks_kept, preserve_index=False),
                   chunks_path, compression="zstd")

    with manifest_path.open() as f:
        manifest = json.load(f)

    doc_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"member": 0, "nonmember": 0})
    chunk_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"member": 0, "nonmember": 0})
    for _, row in docs_kept.iterrows():
        side = "member" if row["split"] == "member_candidate" else "nonmember"
        doc_counts[row["source"]][side] += 1
    cj = chunks_kept.merge(docs_kept[["doc_id", "source", "split"]], on="doc_id")
    for (src, split), n in cj.groupby(["source", "split"]).size().items():
        side = "member" if split == "member_candidate" else "nonmember"
        chunk_counts[src][side] += int(n)

    fails: list[str] = []
    for src, rep in ks_report.items():
        if not rep["ok"]:
            fails.append(
                f"{src}: post-balance KS {rep['ks_post']:.3f} >= ks_max {rep['ks_max']}"
            )

    manifest["doc_counts_per_domain"] = {k: dict(v) for k, v in doc_counts.items()}
    manifest["chunk_counts_per_domain"] = {k: dict(v) for k, v in chunk_counts.items()}
    manifest["ks_report"] = ks_report
    manifest["total_documents"] = int(len(docs_kept))
    manifest["total_chunks"] = int(len(chunks_kept))
    manifest["total_member_chunks"] = sum(c["member"] for c in chunk_counts.values())
    manifest["total_nonmember_chunks"] = sum(c["nonmember"] for c in chunk_counts.values())
    manifest["sanity_failures"] = fails
    manifest["sanity_ok"] = not fails
    manifest["rebalanced_after_dedupe"] = True

    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(json.dumps({
        "docs": int(len(docs_kept)),
        "chunks": int(len(chunks_kept)),
        "doc_counts": manifest["doc_counts_per_domain"],
        "chunk_counts": manifest["chunk_counts_per_domain"],
        "ks_report": ks_report,
        "sanity_ok": manifest["sanity_ok"],
    }, indent=2))


if __name__ == "__main__":
    main()
