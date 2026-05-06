"""P3.0 — extend the Llama-3-8B reference signals with min_k_pct_plus_20.

P2 extracted a full signal set (nll_mean, min_k_pct_20, min_k_pct_plus_20,
zlib_ratio) for VaultGemma but only nll_mean for Gemma-2-2B. P2.6 added
nll_mean for Llama-3-8B on arxiv chunks. P3 needs Llama-3's
min_k_pct_plus_20 too, so the headline reference-subtracted signal
(vg_min_k_pct_plus_20 - llama3_min_k_pct_plus_20) is well-defined.

This script writes shards to artifacts/p2_signals/llama3_8b/ matching the
layout of artifacts/p2_signals/vaultgemma/ but with the column subset
(doc_id, chunk_idx, nll_mean, min_k_pct_plus_20). Resume-safe: skips
chunks already covered by existing shards.

Tokenization detail: chunks.parquet stores Gemma-tokenizer token_ids only,
so we decode each chunk's token_ids back to text and re-tokenize with
Llama-3's tokenizer (the same approach P2.6 used). Llama-3 BOS is
NOT prepended, matching VaultGemma's mid-document signal extraction.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from vgmia.env import load_env

load_env()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("p3_0")

SHARD_ROWS = 5000
SCALAR_COLS = ["doc_id", "chunk_idx", "nll_mean", "min_k_pct_plus_20"]


# ---------------------------------------------------------------------------
# arxiv chunk loading (text reconstructed via Gemma tokenizer)
# ---------------------------------------------------------------------------


def load_arxiv_chunk_text(corpus_dir: Path) -> pd.DataFrame:
    docs = pd.read_parquet(corpus_dir / "documents.parquet")
    chunks = pd.read_parquet(corpus_dir / "chunks.parquet")
    arxiv = chunks.merge(
        docs.loc[docs["source"] == "arxiv", ["doc_id", "split"]],
        on="doc_id",
        how="inner",
    )
    log.info("arxiv chunks loaded: %d", len(arxiv))
    if "text" not in arxiv.columns:
        log.info("decoding token_ids → text via Gemma tokenizer")
        gemma_tok = AutoTokenizer.from_pretrained("google/vaultgemma-1b")
        arxiv["text"] = arxiv["token_ids"].apply(
            lambda ids: gemma_tok.decode(ids, skip_special_tokens=True)
        )
    return arxiv[["doc_id", "chunk_idx", "split", "text"]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Resume support — read existing shards and skip covered (doc_id, chunk_idx)
# ---------------------------------------------------------------------------


def existing_keys(out_dir: Path) -> set[tuple[str, int]]:
    seen: set[tuple[str, int]] = set()
    for shard in sorted(out_dir.glob("shard_*.parquet")):
        try:
            t = pq.read_table(shard, columns=["doc_id", "chunk_idx"])
        except Exception as e:
            log.warning("could not read %s for resume: %s", shard, e)
            continue
        for d, i in zip(t.column("doc_id").to_pylist(), t.column("chunk_idx").to_pylist()):
            seen.add((d, int(i)))
    return seen


def next_shard_index(out_dir: Path) -> int:
    n = 0
    for p in out_dir.glob("shard_*.parquet"):
        try:
            n = max(n, int(p.stem.split("_")[1]) + 1)
        except (IndexError, ValueError):
            continue
    return n


# ---------------------------------------------------------------------------
# Dataset / collate
# ---------------------------------------------------------------------------


class ChunkTextDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int = 1024):
        self.df = df.reset_index(drop=True)
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        enc = self.tok(
            row["text"],
            return_tensors="pt",
            truncation=True,
            max_length=self.max_len,
            add_special_tokens=False,
        )
        ids = enc["input_ids"][0]
        return {
            "doc_id": row["doc_id"],
            "chunk_idx": int(row["chunk_idx"]),
            "input_ids": ids,
            "n_tokens": int(ids.numel()),
        }


def collate_pad(batch, pad_id: int):
    n = len(batch)
    max_len = max(b["n_tokens"] for b in batch)
    input_ids = torch.full((n, max_len), pad_id, dtype=torch.long)
    attn = torch.zeros((n, max_len), dtype=torch.long)
    for i, b in enumerate(batch):
        L = b["n_tokens"]
        input_ids[i, :L] = b["input_ids"]
        attn[i, :L] = 1
    return {
        "doc_ids": [b["doc_id"] for b in batch],
        "chunk_idxs": [b["chunk_idx"] for b in batch],
        "n_tokens": [b["n_tokens"] for b in batch],
        "input_ids": input_ids,
        "attention_mask": attn,
    }


# ---------------------------------------------------------------------------
# Forward pass: compute nll_mean and min_k_pct_plus_20 with pad-masking
# ---------------------------------------------------------------------------


@torch.inference_mode()
def compute_signals(
    df: pd.DataFrame,
    out_dir: Path,
    model_name: str,
    batch_size: int = 4,
    max_len: int = 1024,
    k: float = 0.20,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    skip = existing_keys(out_dir)
    if skip:
        log.info("resuming: %d chunks already in %s", len(skip), out_dir)
    df = df[~df.set_index(["doc_id", "chunk_idx"]).index.isin(skip)].reset_index(drop=True)
    if df.empty:
        log.info("nothing to do — all chunks already extracted")
        return {"chunks_processed": 0, "chunks_skipped_resumed": len(skip)}

    if "HF_TOKEN" not in os.environ:
        raise RuntimeError("HF_TOKEN not set; Llama-3 is gated.")

    log.info("loading reference model: %s", model_name)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map="cuda:0",
    )
    model.eval()
    torch.backends.cuda.matmul.allow_tf32 = True

    ds = ChunkTextDataset(df, tok, max_len=max_len)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=lambda b: collate_pad(b, pad_id=tok.pad_token_id),
    )

    rows: list[dict] = []
    next_idx = next_shard_index(out_dir)

    def _flush() -> None:
        nonlocal next_idx, rows
        if not rows:
            return
        path = out_dir / f"shard_{next_idx:05d}.parquet"
        pq.write_table(
            pa.table({c: [r[c] for r in rows] for c in SCALAR_COLS}),
            path, compression="zstd",
        )
        log.info("wrote %s (%d rows)", path.name, len(rows))
        rows = []
        next_idx += 1

    n_done = 0
    for batch in tqdm(loader, desc="llama3 nll+mk++"):
        ids = batch["input_ids"].to("cuda:0", non_blocking=True)
        attn = batch["attention_mask"].to("cuda:0", non_blocking=True)
        out = model(input_ids=ids, attention_mask=attn)
        logits = out.logits  # [B, T, V]

        shift_logits = logits[:, :-1, :].float()
        shift_labels = ids[:, 1:]
        shift_attn = attn[:, 1:].float()  # [B, T-1]

        # log p(actual_token) at each position
        logsumexp = torch.logsumexp(shift_logits, dim=-1)
        log_p_actual = (
            shift_logits.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1) - logsumexp
        )
        token_nll = -log_p_actual
        denom = shift_attn.sum(dim=-1).clamp_min(1.0)
        nll_mean_b = (token_nll * shift_attn).sum(dim=-1) / denom

        # Min-K%++ — std identity: std(log_softmax(logits)) = std(logits)
        mean_lp = shift_logits.mean(dim=-1) - logsumexp
        std_lp = shift_logits.std(dim=-1).clamp_min(1e-6)
        normalized = (log_p_actual - mean_lp) / std_lp  # [B, T-1]

        B = ids.size(0)
        mk_plus = torch.zeros(B, dtype=torch.float32, device=ids.device)
        for i in range(B):
            valid_n = int(shift_attn[i].sum().item())
            if valid_n == 0:
                mk_plus[i] = 0.0
                continue
            valid_norm = normalized[i][shift_attn[i].bool()]
            n_keep = max(1, int(round(k * valid_n)))
            bottom, _ = torch.topk(valid_norm, n_keep, largest=False)
            mk_plus[i] = bottom.mean()

        for i in range(B):
            rows.append({
                "doc_id": batch["doc_ids"][i],
                "chunk_idx": batch["chunk_idxs"][i],
                "nll_mean": float(nll_mean_b[i].item()),
                "min_k_pct_plus_20": float(mk_plus[i].item()),
            })
            n_done += 1
            if len(rows) >= SHARD_ROWS:
                _flush()

    _flush()
    return {
        "chunks_processed": n_done,
        "chunks_skipped_resumed": len(skip),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", type=Path, default=Path("artifacts/p1_corpus"))
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/p2_signals/llama3_8b"))
    ap.add_argument("--ref-model", type=str, default="meta-llama/Meta-Llama-3-8B")
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    df = load_arxiv_chunk_text(args.corpus_dir)
    stats = compute_signals(df, args.out_dir, args.ref_model, batch_size=args.batch_size)

    manifest = {
        "phase": "P3.0",
        "ref_model": args.ref_model,
        "corpus_dir": str(args.corpus_dir),
        "out_dir": str(args.out_dir),
        "scalar_cols": SCALAR_COLS,
        "stats": stats,
    }
    (args.out_dir / "run_stats.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
