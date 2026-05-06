"""Batched forward-pass driver for P2.

Iterates over chunks.parquet, runs a single forward pass per batch under
inference_mode, computes the per-chunk signals, and streams results to
sharded parquet files. Resume-safe: chunks already represented in any
shard are skipped.

Per-token NLL vectors are written to per-shard .npz files so the small
scalar-signals parquet stays cheap to scan in later phases.
"""
from __future__ import annotations

import glob
import logging
import os
import re
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from vgmia.signals import (
    min_k_pct,
    min_k_pct_plus,
    nll_mean,
    nll_token_fp16,
    per_token_nll,
    zlib_compression_ratio,
)

log = logging.getLogger(__name__)

# Spec: 5000 rows per shard. Tunable but should not change mid-run because
# resume detection works at the row-record level, not by file boundary.
SHARD_ROWS = 5000

# Top-level signals we always emit per-chunk.
SCALAR_COLS_FULL = [
    "doc_id", "chunk_idx",
    "nll_mean",
    "min_k_pct_20", "min_k_pct_plus_20",
    "zlib_ratio",
]
SCALAR_COLS_REF = ["doc_id", "chunk_idx", "nll_mean"]


# --------------------------------------------------------------------------- #
# Resume support
# --------------------------------------------------------------------------- #


def _existing_keys(out_dir: Path) -> set[tuple[str, int]]:
    """All (doc_id, chunk_idx) pairs already written to any shard here."""
    seen: set[tuple[str, int]] = set()
    for shard in sorted(out_dir.glob("shard_*.parquet")):
        try:
            t = pq.read_table(shard, columns=["doc_id", "chunk_idx"])
        except Exception as e:
            log.warning("could not read existing shard %s for resume: %s", shard, e)
            continue
        for d, i in zip(t.column("doc_id").to_pylist(), t.column("chunk_idx").to_pylist()):
            seen.add((d, int(i)))
    return seen


def _next_shard_index(out_dir: Path) -> int:
    pat = re.compile(r"shard_(\d{5})\.parquet$")
    n = 0
    for p in out_dir.glob("shard_*.parquet"):
        m = pat.search(p.name)
        if m:
            n = max(n, int(m.group(1)) + 1)
    return n


# --------------------------------------------------------------------------- #
# Chunk loader
# --------------------------------------------------------------------------- #


def _iter_chunks(
    chunks_path: Path,
    docs_path: Path,
    skip_keys: set[tuple[str, int]],
    need_text: bool,
) -> Iterator[dict]:
    """Yield {doc_id, chunk_idx, token_ids[list[int]], text?} dicts.

    `text` is included only when need_text=True (for zlib_ratio); we
    decode token_ids back to text via the tokenizer in the runner, not
    here, so this loader stays independent of the model.
    """
    t = pq.read_table(chunks_path)
    # We don't need the full doc text here — text is reconstructed by
    # decode in the runner. This keeps memory bounded.
    doc_ids = t.column("doc_id").to_pylist()
    chunk_idxs = t.column("chunk_idx").to_pylist()
    tok_ids_col = t.column("token_ids")
    n = t.num_rows
    for i in range(n):
        key = (doc_ids[i], int(chunk_idxs[i]))
        if key in skip_keys:
            continue
        yield {
            "doc_id": doc_ids[i],
            "chunk_idx": int(chunk_idxs[i]),
            "token_ids": tok_ids_col[i].as_py(),
        }


# --------------------------------------------------------------------------- #
# Shard writer
# --------------------------------------------------------------------------- #


class _ShardWriter:
    """Buffers rows; flushes a shard parquet + matching nll_tokens .npz
    every `SHARD_ROWS` rows, plus once at close."""

    def __init__(self, out_dir: Path, scalar_cols: list[str], emit_nll_tokens: bool):
        self.out_dir = out_dir
        self.tokens_dir = out_dir / "nll_tokens"
        if emit_nll_tokens:
            self.tokens_dir.mkdir(parents=True, exist_ok=True)
        self.scalar_cols = scalar_cols
        self.emit_nll_tokens = emit_nll_tokens
        self._rows: list[dict] = []
        self._nll_tokens: dict[str, np.ndarray] = {}
        self._next_idx = _next_shard_index(out_dir)

    def add(self, row: dict, nll_tok: np.ndarray | None) -> None:
        self._rows.append(row)
        if self.emit_nll_tokens and nll_tok is not None:
            key = f"{row['doc_id']}::{row['chunk_idx']}"
            self._nll_tokens[key] = nll_tok
        if len(self._rows) >= SHARD_ROWS:
            self.flush()

    def flush(self) -> None:
        if not self._rows:
            return
        shard_name = f"shard_{self._next_idx:05d}"
        parquet_path = self.out_dir / f"{shard_name}.parquet"
        cols = {k: [r[k] for r in self._rows] for k in self.scalar_cols}
        pq.write_table(pa.table(cols), parquet_path, compression="zstd")

        if self.emit_nll_tokens and self._nll_tokens:
            np.savez_compressed(
                self.tokens_dir / f"{shard_name}.npz", **self._nll_tokens,
            )
            self._nll_tokens.clear()

        log.info("wrote %s (%d rows)", parquet_path.name, len(self._rows))
        self._rows.clear()
        self._next_idx += 1


# --------------------------------------------------------------------------- #
# Main runner
# --------------------------------------------------------------------------- #


class SignalExtractor:
    """One model, one corpus → sharded signal outputs.

    `mode="full"`  computes nll_mean + nll_token + Min-K% + Min-K%++ + zlib_ratio.
    `mode="ref"`   computes only nll_mean (and skips token-NLL storage).
    """

    def __init__(
        self,
        model,
        tokenizer,
        device: str,
        mode: str = "full",
        batch_size: int = 8,
        log_every: int = 32,
    ):
        assert mode in ("full", "ref"), mode
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.mode = mode
        self.batch_size = batch_size
        self.log_every = log_every

    @torch.inference_mode()
    def _forward_batch(self, ids: torch.Tensor) -> torch.Tensor:
        """Return logits [B, T, V] in bf16/fp16/whatever the model is."""
        out = self.model(input_ids=ids, output_hidden_states=False, return_dict=True)
        return out.logits

    @torch.inference_mode()
    def _process_batch(self, batch: list[dict]) -> tuple[list[dict], list[np.ndarray]]:
        ids = torch.tensor(
            [b["token_ids"] for b in batch], dtype=torch.long, device=self.device,
        )
        logits = self._forward_batch(ids)

        per_tok = per_token_nll(ids, logits)              # [B, T-1] fp32
        nm = nll_mean(per_tok)                            # [B] fp32
        rows: list[dict] = []
        nll_tok_dumps: list[np.ndarray] = []

        if self.mode == "full":
            mk20 = min_k_pct(per_tok, k=0.20)
            mk20p = min_k_pct_plus(ids, logits, k=0.20)
            nll_fp16 = nll_token_fp16(per_tok)            # [B, T-1] fp16
            for i, b in enumerate(batch):
                # zlib needs the original text — decode the chunk's token_ids
                text = self.tokenizer.decode(b["token_ids"], skip_special_tokens=True)
                z = zlib_compression_ratio(text)
                z = max(z, 1e-6)
                rows.append({
                    "doc_id": b["doc_id"],
                    "chunk_idx": b["chunk_idx"],
                    "nll_mean": float(nm[i].item()),
                    "min_k_pct_20": float(mk20[i].item()),
                    "min_k_pct_plus_20": float(mk20p[i].item()),
                    "zlib_ratio": float(nm[i].item()) / z,
                })
                nll_tok_dumps.append(nll_fp16[i].cpu().numpy())
        else:  # ref
            for i, b in enumerate(batch):
                rows.append({
                    "doc_id": b["doc_id"],
                    "chunk_idx": b["chunk_idx"],
                    "nll_mean": float(nm[i].item()),
                })

        return rows, nll_tok_dumps

    def run(
        self,
        chunks_path: Path,
        docs_path: Path,
        out_dir: Path,
    ) -> dict:
        """Drive the extraction. Returns a small stats summary."""
        out_dir.mkdir(parents=True, exist_ok=True)
        scalar_cols = SCALAR_COLS_FULL if self.mode == "full" else SCALAR_COLS_REF
        skip = _existing_keys(out_dir)
        log.info("resuming: %d chunks already in %s", len(skip), out_dir)

        writer = _ShardWriter(
            out_dir, scalar_cols, emit_nll_tokens=(self.mode == "full"),
        )
        feed = _iter_chunks(chunks_path, docs_path, skip, need_text=False)

        n_done = 0
        n_oom_recovers = 0
        t0 = time.time()
        batch: list[dict] = []
        for item in feed:
            batch.append(item)
            if len(batch) < self.batch_size:
                continue
            n_done += self._flush_batch(batch, writer, retry_depth=0)
            batch = []
            if (n_done // self.batch_size) % self.log_every == 0 and n_done:
                dt = time.time() - t0
                log.info("processed %d chunks  rate=%.1f chunks/s  bs=%d",
                         n_done, n_done / max(dt, 1e-3), self.batch_size)

        if batch:
            n_done += self._flush_batch(batch, writer, retry_depth=0)
        writer.flush()

        wall = time.time() - t0
        return {
            "chunks_processed": n_done,
            "chunks_skipped_resumed": len(skip),
            "wall_seconds": round(wall, 2),
            "throughput_chunks_per_sec": round(n_done / max(wall, 1e-3), 2),
            "final_batch_size": self.batch_size,
            "oom_recoveries": n_oom_recovers,
        }

    def _flush_batch(self, batch: list[dict], writer, retry_depth: int) -> int:
        """Process a batch with OOM auto-recovery (halve and retry)."""
        try:
            rows, nll_dumps = self._process_batch(batch)
            for i, row in enumerate(rows):
                tok = nll_dumps[i] if nll_dumps else None
                writer.add(row, tok)
            return len(rows)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(batch) == 1:
                log.error("OOM at batch size 1 on chunk %s::%s — skipping",
                          batch[0]["doc_id"], batch[0]["chunk_idx"])
                return 0
            if retry_depth >= 4:
                log.error("OOM retry depth %d exceeded — skipping batch", retry_depth)
                return 0
            new_bs = max(1, len(batch) // 2)
            log.warning("OOM at batch=%d → splitting to halves of %d (retry depth %d)",
                        len(batch), new_bs, retry_depth + 1)
            self.batch_size = min(self.batch_size, new_bs)
            n = 0
            for i in range(0, len(batch), new_bs):
                n += self._flush_batch(batch[i : i + new_bs], writer, retry_depth + 1)
            return n
