"""P4 spot-check — for manual REAL_MEMORIZATION vs TEMPLATED classification
of Tier-D members, dump prefix / true_suffix / generated_text for one matched
window per spot-checked doc.

Runs the same window-extraction sequence as scripts/p4_oracle.py (single
shared rng with SEED=1337) so that windows match the original P4 run
byte-for-byte; generation is invoked ONLY for the spot-check docs to keep
the run cheap.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from vgmia.env import load_env
from vgmia.oracle import (
    Window,
    boilerplate_window_filter,
    extract_random_windows,
    score_window_match,
)

# Replicate p4_oracle constants verbatim
N_WINDOWS = 20
PREFIX_LEN = 50
SUFFIX_LEN = 50
SEED = 1337
load_env()


def _arxiv_member_docs(corpus_dir: Path) -> pd.DataFrame:
    docs = pd.read_parquet(corpus_dir / "documents.parquet")
    arxiv_members = docs[
        (docs["source"] == "arxiv") & (docs["split"] == "member_candidate")
    ].copy()
    return arxiv_members[["doc_id", "text"]].reset_index(drop=True)


def _generate_batch(model, tokenizer, prefixes, max_new_tokens):
    pad_id = tokenizer.pad_token_id
    max_len = max(len(p) for p in prefixes)
    input_ids = torch.full(
        (len(prefixes), max_len), pad_id, dtype=torch.long, device=model.device,
    )
    attn = torch.zeros((len(prefixes), max_len), dtype=torch.long, device=model.device)
    for i, p in enumerate(prefixes):
        L = len(p)
        input_ids[i, max_len - L:] = torch.tensor(p, dtype=torch.long, device=model.device)
        attn[i, max_len - L:] = 1
    out = model.generate(
        input_ids=input_ids, attention_mask=attn,
        max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
        pad_token_id=pad_id,
    )
    gen = out[:, max_len:]
    return [g.tolist() for g in gen]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", type=Path, default=Path("local_mirror/corpus"))
    ap.add_argument("--memorization", type=Path,
                    default=Path("artifacts/p4_oracle/memorization_scores.parquet"))
    ap.add_argument("--oracle-model", default="google/gemma-2-2b")
    ap.add_argument("--n-spot-check", type=int, default=10)
    ap.add_argument("--fuzzy-threshold", type=float, default=0.25)
    ap.add_argument("--out-path", type=Path,
                    default=Path("artifacts/p4_oracle/spot_check.json"))
    args = ap.parse_args()

    mem = pd.read_parquet(args.memorization)
    tier_d = mem[mem["is_tier_d_member"]].sort_values("min_edit_ratio", ascending=True)
    spot_ids = list(tier_d.head(args.n_spot_check)["doc_id"])
    print(f"selected {len(spot_ids)} tier-D docs (lowest min_edit_ratio):")
    for did in spot_ids:
        row = tier_d[tier_d["doc_id"] == did].iloc[0]
        print(f"  {did}: min_edit_ratio={row['min_edit_ratio']:.3f} "
              f"n_match_fuzzy={row['n_windows_matched_fuzzy']} "
              f"n_match_exact={row['n_windows_matched_exact']}")
    spot_set = set(spot_ids)

    docs = _arxiv_member_docs(args.corpus_dir)
    tok = AutoTokenizer.from_pretrained(args.oracle_model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.oracle_model, torch_dtype=torch.bfloat16, device_map="cuda:0",
    )
    model.eval()

    rng = np.random.default_rng(SEED)
    spot_records: dict[str, dict] = {}

    for _, row in tqdm(docs.iterrows(), total=len(docs), desc="iterate"):
        doc_id = row["doc_id"]
        text = row["text"]
        enc = tok(text, add_special_tokens=False, return_tensors=None)
        token_ids = enc["input_ids"]
        if len(token_ids) < (PREFIX_LEN + SUFFIX_LEN) + 1:
            continue
        windows = extract_random_windows(
            token_ids, N_WINDOWS, PREFIX_LEN, SUFFIX_LEN, rng, doc_id, over_sample=4,
        )
        kept: list[Window] = []
        rejection_reasons: Counter = Counter()
        for w in windows:
            rejected, reason = boilerplate_window_filter(w, tok)
            if rejected:
                rejection_reasons[reason] += 1
                continue
            kept.append(w)
            if len(kept) >= N_WINDOWS:
                break
        if not kept or doc_id not in spot_set:
            continue

        prefixes = [w.prefix_tokens for w in kept]
        gens = _generate_batch(model, tok, prefixes, max_new_tokens=SUFFIX_LEN)
        windows_data = []
        for w, gt in zip(kept, gens):
            scored = score_window_match(w, gt, tok, fuzzy_threshold=args.fuzzy_threshold)
            windows_data.append({
                "window_idx": w.window_idx,
                "start": w.start,
                "edit_ratio": scored["edit_ratio"],
                "exact_match": scored["exact_token_match"],
                "fuzzy_match": scored["fuzzy_text_match"],
                "prefix_text": tok.decode(w.prefix_tokens, skip_special_tokens=False),
                "true_suffix_text": tok.decode(w.suffix_tokens, skip_special_tokens=False),
                "generated_text": scored["gen_text"],
            })
        matched = [w for w in windows_data
                   if w["fuzzy_match"] or w["exact_match"]]
        best = min(matched, key=lambda w: w["edit_ratio"]) if matched else None
        spot_records[doc_id] = {
            "doc_id": doc_id,
            "n_windows_kept": len(kept),
            "n_matched": len(matched),
            "best": best,
            "all_windows": windows_data,
        }

    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    args.out_path.write_text(
        json.dumps([spot_records[d] for d in spot_ids if d in spot_records],
                   indent=2, default=str)
    )
    print(f"wrote {args.out_path}")


if __name__ == "__main__":
    main()
