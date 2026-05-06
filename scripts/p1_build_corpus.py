"""P1: build the document/chunk corpus.

Streams members + non-members from each domain, tokenizes against the
VaultGemma tokenizer, applies the 5k–50k length filter, balances per-domain
length distributions to keep KS < ks_max, chunks into 1024-token windows,
and writes:

    <out_dir>/p1_corpus/documents.parquet
    <out_dir>/p1_corpus/chunks.parquet
    <out_dir>/p1_corpus/manifest.json
    <out_dir>/p1_corpus/skipped.jsonl

This phase does NOT need a GPU (tokenizer only). It does need network
access and:
    HF_TOKEN  — VaultGemma tokenizer + Wikipedia HF dump
    GH_TOKEN  — GitHub search/contents API rate limits
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from vgmia.corpus import arxiv as arxiv_loader
from vgmia.corpus import github as gh_loader
from vgmia.corpus import wiki as wiki_loader
from vgmia.corpus.dates import in_buffer
from vgmia.corpus.filter import balance_by_length, ks_statistic
from vgmia.corpus.tokenize import chunk_tokens, encode_full, get_vault_tokenizer
from vgmia.corpus.types import RawDoc, Skip, TokenizedDoc
from vgmia.env import load_env
from vgmia.manifest import code_sha, config_hash

load_env()  # populate HF_TOKEN/GH_TOKEN from .env before any HTTP / HF call

log = logging.getLogger("p1_build_corpus")

LOADERS = {
    "wiki": wiki_loader,
    "arxiv": arxiv_loader,
    "github": gh_loader,
}


# --------------------------------------------------------------------------- #
# Pipeline stages
# --------------------------------------------------------------------------- #


def _stream_domain(
    source: str,
    domain_cfg: dict[str, Any],
    default_target_n: int,
    cache_dir: Path,
) -> Iterator[tuple[str, RawDoc]]:
    """Yield ('member_candidate'|'nonmember', RawDoc) from one loader.

    Per-domain `target_per_side` in domain_cfg overrides the global default —
    needed because Wikipedia FA-on-both-sides has a hard ~20–50 ceiling
    while arxiv and github can hit thousands.
    """
    mod = LOADERS[source]
    target_n = int(domain_cfg.get("target_per_side", default_target_n))
    log.info("=== %s: members (target=%d) ===", source, target_n)
    for d in mod.fetch_members(
        domain_cfg, target_n=target_n,
        oversample=domain_cfg["oversample_factor"], cache_dir=cache_dir,
    ):
        yield "member_candidate", d
    log.info("=== %s: nonmembers (target=%d) ===", source, target_n)
    for d in mod.fetch_nonmembers(
        domain_cfg, target_n=target_n,
        oversample=domain_cfg["oversample_factor"], cache_dir=cache_dir,
    ):
        yield "nonmember", d


def _tokenize_and_filter(
    docs: list[RawDoc],
    *,
    min_tok: int,
    max_tok: int,
    skipped: list[Skip],
) -> list[TokenizedDoc]:
    tok = get_vault_tokenizer()
    out: list[TokenizedDoc] = []
    for d in docs:
        try:
            ids = encode_full(tok, d.text)
        except Exception as e:
            skipped.append(Skip(d.source, d.split, "tokenize_error", {"err": str(e)}))
            continue
        n = len(ids)
        if n < min_tok:
            skipped.append(Skip(d.source, d.split, "too_short", {"n_tokens": n}))
            continue
        if n > max_tok:
            skipped.append(Skip(d.source, d.split, "too_long", {"n_tokens": n}))
            continue
        out.append(TokenizedDoc(raw=d, n_tokens=n, token_ids=ids))
    return out


def _balance_per_domain(
    docs: list[TokenizedDoc],
    *,
    rng: random.Random,
    ks_max_global: float,
    ks_max_per_domain: dict[str, float],
) -> tuple[list[TokenizedDoc], dict[str, dict[str, float]]]:
    """For each source, balance member/nonmember length distributions."""
    by_src: dict[str, list[TokenizedDoc]] = defaultdict(list)
    for d in docs:
        by_src[d.raw.source].append(d)

    kept: list[TokenizedDoc] = []
    ks_report: dict[str, dict[str, float]] = {}
    for src, group in by_src.items():
        m = [(d, d.n_tokens) for d in group if d.raw.split == "member_candidate"]
        nm = [(d, d.n_tokens) for d in group if d.raw.split == "nonmember"]
        ks_pre = ks_statistic([n for _, n in m], [n for _, n in nm])

        items = m + nm
        splits = ["member_candidate"] * len(m) + ["nonmember"] * len(nm)
        balanced = balance_by_length(items, splits, rng=rng)
        kept_src = [d for d, _ in balanced]
        kept.extend(kept_src)

        m2 = [d.n_tokens for d in kept_src if d.raw.split == "member_candidate"]
        nm2 = [d.n_tokens for d in kept_src if d.raw.split == "nonmember"]
        ks_post = ks_statistic(m2, nm2)
        ks_max = ks_max_per_domain.get(src, ks_max_global)
        ks_report[src] = {
            "ks_pre": ks_pre, "ks_post": ks_post,
            "ks_max": ks_max,
            "n_members_pre": len(m), "n_nonmembers_pre": len(nm),
            "n_members_post": len(m2), "n_nonmembers_post": len(nm2),
            "ok": ks_post < ks_max,
        }
        log.info(
            "%s: KS pre=%.3f post=%.3f (max=%.2f)  members %d→%d  nonmembers %d→%d",
            src, ks_pre, ks_post, ks_max, len(m), len(m2), len(nm), len(nm2),
        )
    return kept, ks_report


# --------------------------------------------------------------------------- #
# Output writers
# --------------------------------------------------------------------------- #


def _write_documents(path: Path, docs: list[TokenizedDoc]) -> None:
    rows = {
        "doc_id": [d.raw.doc_id for d in docs],
        "source": [d.raw.source for d in docs],
        "split": [d.raw.split for d in docs],
        "text": [d.raw.text for d in docs],
        "n_tokens": [d.n_tokens for d in docs],
        "created_at": [d.raw.created_at for d in docs],
        "metadata": [json.dumps(d.raw.metadata, sort_keys=True) for d in docs],
    }
    table = pa.table(rows)
    pq.write_table(table, path, compression="zstd")


def _write_chunks(path: Path, docs: list[TokenizedDoc], chunk_size: int) -> int:
    doc_ids: list[str] = []
    chunk_idxs: list[int] = []
    token_ids_list: list[list[int]] = []
    n_tokens_list: list[int] = []
    for d in docs:
        chunks = chunk_tokens(d.token_ids, chunk_size)
        for i, c in enumerate(chunks):
            doc_ids.append(d.raw.doc_id)
            chunk_idxs.append(i)
            token_ids_list.append(c)
            n_tokens_list.append(len(c))
    table = pa.table(
        {
            "doc_id": doc_ids,
            "chunk_idx": chunk_idxs,
            "token_ids": pa.array(token_ids_list, type=pa.list_(pa.int32())),
            "n_tokens": n_tokens_list,
        }
    )
    pq.write_table(table, path, compression="zstd")
    return len(doc_ids)


def _write_skipped(path: Path, skipped: list[Skip]) -> None:
    with path.open("w") as f:
        for s in skipped:
            f.write(json.dumps({
                "source": s.source, "split": s.split,
                "reason": s.reason, "detail": s.detail,
            }) + "\n")


def _length_summary(values: list[int]) -> dict[str, float] | None:
    if not values:
        return None
    arr = np.asarray(values)
    return {
        "n": int(len(arr)),
        "p10": float(np.percentile(arr, 10)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "min": int(arr.min()),
        "max": int(arr.max()),
        "mean": float(arr.mean()),
    }


def _date_histogram(docs: list[TokenizedDoc], split: str) -> dict[str, int]:
    by_month: Counter[str] = Counter()
    for d in docs:
        if d.raw.split != split:
            continue
        by_month[d.raw.created_at[:7]] += 1
    return dict(sorted(by_month.items()))


# --------------------------------------------------------------------------- #
# Sanity checks
# --------------------------------------------------------------------------- #


def _sanity(
    docs: list[TokenizedDoc],
    *,
    ks_report: dict[str, dict[str, float]],
    buffer_start: str,
    buffer_end: str,
    n_chunks: int,
) -> tuple[bool, list[str]]:
    fails: list[str] = []
    for d in docs:
        if in_buffer(d.raw.created_at, buffer_start, buffer_end):
            fails.append(
                f"doc {d.raw.doc_id} ({d.raw.source}/{d.raw.split}) "
                f"created_at {d.raw.created_at} is in buffer "
                f"[{buffer_start}, {buffer_end})"
            )
            break  # one example is enough — stop spamming the report
    for src, rep in ks_report.items():
        if not rep["ok"]:
            fails.append(
                f"{src}: post-balance KS {rep['ks_post']:.3f} "
                f">= ks_max {rep.get('ks_max', '?')}"
            )
    if n_chunks == 0:
        fails.append("no chunks produced")
    return (not fails), fails


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def _deep_merge(base: Any, overlay: Any) -> Any:
    """Recursively merge `overlay` into `base`. Overlay values win at leaves;
    dict children are merged. Used to layer e.g. configs/local_paths.yaml on
    top of configs/base.yaml without duplicating the whole file.
    """
    if isinstance(base, dict) and isinstance(overlay, dict):
        out = dict(base)
        for k, v in overlay.items():
            out[k] = _deep_merge(base.get(k), v) if k in base else v
        return out
    return overlay if overlay is not None else base


def main() -> None:
    ap = argparse.ArgumentParser(description="P1 corpus construction.")
    ap.add_argument(
        "--config", required=True, action="append",
        help="YAML config; pass repeatedly to layer overrides (last wins)",
    )
    ap.add_argument("--out-dir", default="artifacts")
    ap.add_argument("--log-level", default="INFO")
    ap.add_argument(
        "--sources", default="wiki,arxiv,github",
        help="comma-separated subset of sources to run",
    )
    args = ap.parse_args()

    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        level=args.log_level,
    )

    cfg: dict[str, Any] = {}
    for path in args.config:
        with open(path) as f:
            cfg = _deep_merge(cfg, yaml.safe_load(f))
    p1 = cfg["p1_corpus"]
    chunk_size = cfg["chunk_tokens"]

    rng = random.Random(cfg["seed"])
    cache_dir = Path(cfg["paths"].get("corpora", "corpora_cache")).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)

    out_dir = Path(args.out_dir) / "p1_corpus"
    out_dir.mkdir(parents=True, exist_ok=True)

    skipped: list[Skip] = []

    raw_docs: list[RawDoc] = []
    seen_doc_ids: set[str] = set()
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    for src in sources:
        if src not in LOADERS:
            log.warning("unknown source '%s', skipping", src)
            continue
        domain_cfg = p1["domains"][src]
        if not domain_cfg.get("enabled", True):
            log.info("source %s disabled in config, skipping", src)
            continue
        try:
            for split, doc in _stream_domain(
                src, domain_cfg, default_target_n=p1["target_per_side"],
                cache_dir=cache_dir,
            ):
                # Safety net — loaders are supposed to dedupe internally,
                # but a leak here is silent corpus corruption (counts off,
                # chunks double-written), so re-check.
                if doc.doc_id in seen_doc_ids:
                    skipped.append(Skip(
                        doc.source, doc.split, "duplicate_doc_id",
                        {"doc_id": doc.doc_id},
                    ))
                    continue
                seen_doc_ids.add(doc.doc_id)
                raw_docs.append(doc)
        except Exception as e:
            # Loader-level catastrophic failure (e.g. HF auth). Record but
            # don't kill the run — other domains may succeed.
            log.exception("source %s aborted: %s", src, e)
            skipped.append(Skip(src, "?", "loader_aborted", {"err": str(e)}))

    log.info("fetched %d raw candidate docs across all domains", len(raw_docs))

    tokenized = _tokenize_and_filter(
        raw_docs,
        min_tok=p1["min_doc_tokens"],
        max_tok=p1["max_doc_tokens"],
        skipped=skipped,
    )
    log.info("after length filter: %d docs", len(tokenized))

    ks_max_per_domain = {
        src: dc["ks_max"] for src, dc in p1["domains"].items() if "ks_max" in dc
    }
    balanced, ks_report = _balance_per_domain(
        tokenized, rng=rng,
        ks_max_global=p1["ks_max"],
        ks_max_per_domain=ks_max_per_domain,
    )
    log.info("after per-domain length balance: %d docs", len(balanced))

    docs_path = out_dir / "documents.parquet"
    chunks_path = out_dir / "chunks.parquet"
    manifest_path = out_dir / "manifest.json"
    skipped_path = out_dir / "skipped.jsonl"

    _write_documents(docs_path, balanced)
    n_chunks = _write_chunks(chunks_path, balanced, chunk_size)
    _write_skipped(skipped_path, skipped)

    sanity_ok, sanity_fails = _sanity(
        balanced, ks_report=ks_report,
        buffer_start=p1["buffer_start"], buffer_end=p1["buffer_end"],
        n_chunks=n_chunks,
    )

    # Manifest
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"member": 0, "nonmember": 0})
    chunk_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"member": 0, "nonmember": 0})
    length_dist: dict[str, dict[str, dict[str, float] | None]] = defaultdict(dict)
    date_dist: dict[str, dict[str, dict[str, int]]] = defaultdict(dict)

    for d in balanced:
        side = "member" if d.raw.split == "member_candidate" else "nonmember"
        counts[d.raw.source][side] += 1
        chunk_counts[d.raw.source][side] += len(chunk_tokens(d.token_ids, chunk_size))

    for src in sources:
        m_lens = [d.n_tokens for d in balanced if d.raw.source == src and d.raw.split == "member_candidate"]
        nm_lens = [d.n_tokens for d in balanced if d.raw.source == src and d.raw.split == "nonmember"]
        length_dist[src]["member"] = _length_summary(m_lens)
        length_dist[src]["nonmember"] = _length_summary(nm_lens)
        date_dist[src]["member"] = _date_histogram(
            [d for d in balanced if d.raw.source == src], "member_candidate",
        )
        date_dist[src]["nonmember"] = _date_histogram(
            [d for d in balanced if d.raw.source == src], "nonmember",
        )

    manifest = {
        "phase": "P1",
        "code_sha": code_sha(),
        "config_hash": config_hash(cfg),
        "sources_run": sources,
        "doc_counts_per_domain": {k: dict(v) for k, v in counts.items()},
        "chunk_counts_per_domain": {k: dict(v) for k, v in chunk_counts.items()},
        "length_distribution": {k: dict(v) for k, v in length_dist.items()},
        "date_histogram": {k: dict(v) for k, v in date_dist.items()},
        "ks_report": ks_report,
        "total_documents": len(balanced),
        "total_chunks": n_chunks,
        "total_member_chunks": sum(c["member"] for c in chunk_counts.values()),
        "total_nonmember_chunks": sum(c["nonmember"] for c in chunk_counts.values()),
        "skipped_count": len(skipped),
        "skipped_reasons": dict(Counter(s.reason for s in skipped)),
        "sanity_ok": sanity_ok,
        "sanity_failures": sanity_fails,
        "outputs": {
            "documents": str(docs_path),
            "chunks": str(chunks_path),
            "skipped": str(skipped_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(json.dumps(manifest, indent=2, sort_keys=True))

    if not sanity_ok:
        sys.exit(f"P1 sanity FAILED: {sanity_fails}")


if __name__ == "__main__":
    main()
