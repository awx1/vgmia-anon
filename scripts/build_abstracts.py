"""Extract arxiv abstracts from artifacts/p1_corpus/documents.parquet and
write a parallel corpus at artifacts/p1_corpus_abstracts/{documents,chunks}.parquet.

Heuristic extraction: in this preprocessed corpus, abstracts sit between the
title-block `===...===` divider and the first `§ ` section header. Apply
minimal validation (start with capital letter, ≥60% alpha, ≥100 VG tokens).

For chunks.parquet we write FIXED-length L=128 token chunks (truncate
longer abstracts; pad shorter with eos_token). The P2 runner stacks
batches with `torch.tensor([...])` and requires uniform-length token_ids;
without this the runner fails on the abstracts corpus. Texts in
documents.parquet retain the FULL abstract (untruncated) so the oracle
can draw whatever windows it needs.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from vgmia.env import load_env

VG_TOKENIZER = "google/vaultgemma-1b"
MIN_TOKENS = 100
CHUNK_LEN = 128

_DIVIDER = re.compile(r"={20,}")
_SECTION = re.compile(r"\n\s*§ ")
_PROSE_START = re.compile(r"^[A-Z\"'(]")


def _first_prose(text: str) -> str | None:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    for p in paras:
        if not _PROSE_START.match(p):
            continue
        n_alpha = sum(1 for c in p if c.isalpha())
        n_nonws = sum(1 for c in p if not c.isspace())
        if n_nonws < 100:
            continue
        if n_alpha / max(n_nonws, 1) < 0.6:
            continue
        return re.sub(r"\s+", " ", p).strip()
    return None


def extract_abstract(text: str) -> str | None:
    divs = list(_DIVIDER.finditer(text))
    if divs:
        end = divs[0].end()
        sec = _SECTION.search(text[end:end + 5000])
        chunk = text[end:end + sec.start()] if sec else text[end:end + 3000]
        return _first_prose(chunk)
    return _first_prose(text[:3000])


def main() -> None:
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-corpus", type=Path,
                    default=Path("artifacts/p1_corpus/documents.parquet"))
    ap.add_argument("--out-dir", type=Path,
                    default=Path("artifacts/p1_corpus_abstracts"))
    ap.add_argument("--tokenizer", default=VG_TOKENIZER)
    ap.add_argument("--chunk-len", type=int, default=CHUNK_LEN)
    args = ap.parse_args()

    docs = pd.read_parquet(args.in_corpus)
    arxiv = docs[docs["source"] == "arxiv"].copy().reset_index(drop=True)
    print(f"input arxiv docs: {len(arxiv)}")

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    eos = tok.eos_token_id

    rows, chunk_rows = [], []
    n_kept = n_no_abstract = n_too_short = 0
    for _, r in arxiv.iterrows():
        ab = extract_abstract(r["text"])
        if not ab:
            n_no_abstract += 1
            continue
        ids = tok(ab, add_special_tokens=False)["input_ids"]
        n = len(ids)
        if n < MIN_TOKENS:
            n_too_short += 1
            continue
        # Uniform-length chunk: truncate or eos-pad to args.chunk_len
        chunk_ids = ids[:args.chunk_len] if n >= args.chunk_len \
                    else ids + [eos] * (args.chunk_len - n)
        new_doc_id = f"{r['doc_id']}_abs"
        rows.append({
            "doc_id": new_doc_id,
            "source": "arxiv",  # keep label so existing scripts work unchanged
            "split": r["split"],
            "text": ab,
            "n_tokens": int(n),
            "created_at": r["created_at"],
            "metadata": json.dumps(
                {"parent_doc_id": r["doc_id"], "kind": "abstract"}),
        })
        chunk_rows.append({
            "doc_id": new_doc_id,
            "chunk_idx": 0,
            "token_ids": chunk_ids,
            "n_tokens": args.chunk_len,
        })
        n_kept += 1

    print(f"kept: {n_kept}")
    print(f"  no extractable abstract: {n_no_abstract}")
    print(f"  too short (<{MIN_TOKENS} tokens): {n_too_short}")

    df_d = pd.DataFrame(rows)
    df_c = pd.DataFrame(chunk_rows)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df_d, preserve_index=False),
                   args.out_dir / "documents.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pandas(df_c, preserve_index=False),
                   args.out_dir / "chunks.parquet", compression="zstd")
    print(f"wrote {args.out_dir}/documents.parquet ({len(df_d)} rows)")
    print(f"wrote {args.out_dir}/chunks.parquet ({len(df_c)} rows, "
          f"uniform {args.chunk_len}-token chunks)")
    print(f"split counts:\n{df_d['split'].value_counts()}")
    print(f"original n_tokens distribution:\n{df_d['n_tokens'].describe()}")


if __name__ == "__main__":
    main()
