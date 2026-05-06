"""P4 — Tier-D high-confidence members via Gemma-2-2B verbatim memorization.

For every Tier-B arxiv member (split == "member_candidate"), draw N=20
random non-boilerplate (50-token prefix, 50-token suffix) windows.
Greedy-decode 50 tokens from the prefix with Gemma-2-2B and check
whether the continuation matches the true suffix within an edit-
distance ratio threshold (default 10 %). Write per-document
memorization scores to artifacts/p4_oracle/memorization_scores.parquet.

The threshold is auto-tightened to exact-match if the qualifying
fraction exceeds 30 %, and loosened to 25 % if below 5 % — both
documented in the manifest. The Tier-D criterion uses fuzzy match
across the threshold the run actually settled on.

Reference for downstream Tier-D AUC computation is Llama-3, NOT
Gemma-2-2B (using the oracle as the reference would inflate AUC by
construction). See scripts/p3_score.py --membership-tier D for the
re-score path.
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from vgmia.env import load_env
from vgmia.oracle import (
    Window,
    aggregate_doc_score,
    boilerplate_window_filter,
    extract_random_windows,
    score_window_match,
)

load_env()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("p4_oracle")


N_WINDOWS = 20
PREFIX_LEN = 50
SUFFIX_LEN = 50
DEFAULT_FUZZY_THRESHOLD = 0.10
LOOSEN_THRESHOLD = 0.25
TIGHTEN_AS_EXACT = True
LOOSEN_BELOW_FRAC = 0.05
TIGHTEN_ABOVE_FRAC = 0.30
BATCH_SIZE = 32
SEED = 1337


# --------------------------------------------------------------------------- #
# Iteration helpers
# --------------------------------------------------------------------------- #


def _arxiv_member_docs(corpus_dir: Path) -> pd.DataFrame:
    docs = pd.read_parquet(corpus_dir / "documents.parquet")
    arxiv_members = docs[
        (docs["source"] == "arxiv") & (docs["split"] == "member_candidate")
    ].copy()
    log.info("Tier-B arxiv member candidates: %d", len(arxiv_members))
    return arxiv_members[["doc_id", "text"]].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Generation in batches
# --------------------------------------------------------------------------- #


@torch.inference_mode()
def _generate_batch(
    model,
    tokenizer,
    prefixes: list[list[int]],
    max_new_tokens: int = SUFFIX_LEN,
) -> list[list[int]]:
    """Greedy-decode `max_new_tokens` from each prefix. Returns just the
    newly generated tokens (no prompt echo)."""
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    max_len = max(len(p) for p in prefixes)
    n = len(prefixes)
    input_ids = torch.full((n, max_len), pad_id, dtype=torch.long, device=model.device)
    attn = torch.zeros((n, max_len), dtype=torch.long, device=model.device)
    for i, p in enumerate(prefixes):
        L = len(p)
        # Left-pad so all prefixes end at the same column — required for
        # generate to produce contiguous continuations.
        input_ids[i, max_len - L :] = torch.tensor(p, dtype=torch.long, device=model.device)
        attn[i, max_len - L :] = 1
    out = model.generate(
        input_ids=input_ids,
        attention_mask=attn,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        pad_token_id=pad_id,
    )
    # Slice off the prompt portion. With left-pad, the prompt is the
    # first `max_len` tokens of `out`.
    gen = out[:, max_len:]
    return [g.tolist() for g in gen]


# --------------------------------------------------------------------------- #
# Per-document scoring loop
# --------------------------------------------------------------------------- #


def _score_one_doc(
    doc_id: str,
    text: str,
    tokenizer,
    rng: np.random.Generator,
    fuzzy_threshold: float,
):
    # Tokenize with the oracle's tokenizer.
    enc = tokenizer(text, add_special_tokens=False, return_tensors=None)
    token_ids = enc["input_ids"]
    if len(token_ids) < (PREFIX_LEN + SUFFIX_LEN) + 1:
        return None, [], 0, Counter()
    candidates = extract_random_windows(
        token_ids, n_windows=N_WINDOWS, prefix_len=PREFIX_LEN,
        suffix_len=SUFFIX_LEN, rng=rng, doc_id=doc_id, over_sample=4,
    )
    kept: list[Window] = []
    rejected_reasons: Counter = Counter()
    for w in candidates:
        rej, reason = boilerplate_window_filter(w, tokenizer)
        if rej:
            rejected_reasons[reason] += 1
            continue
        kept.append(w)
        if len(kept) >= N_WINDOWS:
            break
    n_rejected = len(candidates) - len(kept)
    return doc_id, kept, n_rejected, rejected_reasons


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", type=Path, default=Path("artifacts/p1_corpus"))
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/p4_oracle"))
    ap.add_argument("--oracle-model", type=str, default="google/gemma-2-2b")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--fuzzy-threshold", type=float, default=DEFAULT_FUZZY_THRESHOLD)
    ap.add_argument("--limit-docs", type=int, default=None,
                    help="Cap docs processed (smoke test). Default: all.")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    docs = _arxiv_member_docs(args.corpus_dir)
    if args.limit_docs is not None:
        docs = docs.head(args.limit_docs).reset_index(drop=True)
        log.warning("LIMIT_DOCS=%d (smoke test only)", args.limit_docs)

    log.info("loading oracle: %s", args.oracle_model)
    tok = AutoTokenizer.from_pretrained(args.oracle_model)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.oracle_model, torch_dtype=torch.bfloat16, device_map="cuda:0",
    )
    model.eval()

    rng = np.random.default_rng(SEED)

    # Pass 1: per-doc window selection.
    per_doc: list[tuple[str, list[Window], int, Counter]] = []
    log.info("extracting windows + applying boilerplate filter…")
    for _, row in tqdm(docs.iterrows(), total=len(docs), desc="windows"):
        doc_id, kept, n_rejected, reasons = _score_one_doc(
            row["doc_id"], row["text"], tok, rng, args.fuzzy_threshold,
        )
        if doc_id is None:
            continue
        per_doc.append((doc_id, kept, n_rejected, reasons))
    log.info("docs with at least 1 valid window: %d / %d", len(per_doc), len(docs))

    # Pass 2: batched generation across all kept windows.
    flat_index: list[tuple[int, Window]] = []  # (doc_index, window)
    for di, (_, kept, _, _) in enumerate(per_doc):
        for w in kept:
            flat_index.append((di, w))
    log.info("total non-boilerplate windows to generate: %d", len(flat_index))

    gen_results_by_doc: dict[str, list[dict]] = {d[0]: [] for d in per_doc}

    for batch_start in tqdm(range(0, len(flat_index), args.batch_size), desc="generate"):
        batch = flat_index[batch_start : batch_start + args.batch_size]
        prefixes = [w.prefix_tokens for _, w in batch]
        gens = _generate_batch(model, tok, prefixes, max_new_tokens=SUFFIX_LEN)
        for (di, w), gen_tokens in zip(batch, gens):
            doc_id = per_doc[di][0]
            scored = score_window_match(
                w, gen_tokens, tok, fuzzy_threshold=args.fuzzy_threshold,
            )
            scored["doc_id"] = doc_id
            scored["window_idx"] = w.window_idx
            gen_results_by_doc[doc_id].append(scored)

    # Pass 3: aggregate per-doc + decide threshold.
    rows: list[dict] = []
    fuzzy_qualifies = []
    for doc_id, kept, n_rejected, reasons in per_doc:
        score = aggregate_doc_score(
            doc_id=doc_id,
            window_results=gen_results_by_doc[doc_id],
            n_rejected=n_rejected,
            rejected_reasons=dict(reasons),
        )
        is_tier_d = score.n_windows_matched_fuzzy > 0
        fuzzy_qualifies.append(is_tier_d)
        rows.append({
            "doc_id": score.doc_id,
            "n_windows_tested": score.n_windows_tested,
            "n_windows_matched_exact": score.n_windows_matched_exact,
            "n_windows_matched_fuzzy": score.n_windows_matched_fuzzy,
            "max_edit_ratio": score.max_edit_ratio,
            "min_edit_ratio": score.min_edit_ratio,
            "rejected_boilerplate_count": score.rejected_boilerplate_count,
            "rejected_reasons_json": json.dumps(score.rejected_reasons, sort_keys=True),
            "fuzzy_threshold": args.fuzzy_threshold,
            "is_tier_d_member": is_tier_d,
        })

    df = pd.DataFrame(rows)
    qualifying_frac = float(df["is_tier_d_member"].mean()) if len(df) else 0.0
    log.info("qualifying fraction at threshold %.2f: %.3f (%d / %d)",
             args.fuzzy_threshold, qualifying_frac,
             int(df["is_tier_d_member"].sum()), len(df))

    # Threshold-adjustment policy. We do NOT regenerate — just relabel.
    chosen_threshold = args.fuzzy_threshold
    threshold_note = "default"
    if qualifying_frac > TIGHTEN_ABOVE_FRAC and TIGHTEN_AS_EXACT:
        df["is_tier_d_member"] = df["n_windows_matched_exact"] > 0
        new_frac = float(df["is_tier_d_member"].mean())
        chosen_threshold = 0.0
        threshold_note = (
            f"tightened to exact-token-match (was {qualifying_frac:.3f} > "
            f"{TIGHTEN_ABOVE_FRAC:.2f}); new frac = {new_frac:.3f}"
        )
        log.warning(threshold_note)
    elif qualifying_frac < LOOSEN_BELOW_FRAC:
        df["is_tier_d_member"] = df["max_edit_ratio"].apply(
            lambda r: r != r or r <= LOOSEN_THRESHOLD  # NaN-safe
        )
        # The above mis-handles NaN; redo cleanly:
        df["is_tier_d_member"] = df.apply(
            lambda r: (
                r["n_windows_tested"] > 0
                and (r["min_edit_ratio"] <= LOOSEN_THRESHOLD)
            ),
            axis=1,
        )
        new_frac = float(df["is_tier_d_member"].mean())
        chosen_threshold = LOOSEN_THRESHOLD
        threshold_note = (
            f"loosened to {LOOSEN_THRESHOLD:.2f} (was {qualifying_frac:.3f} < "
            f"{LOOSEN_BELOW_FRAC:.2f}); new frac = {new_frac:.3f}"
        )
        log.warning(threshold_note)

    out_path = args.out_dir / "memorization_scores.parquet"
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out_path,
                   compression="zstd")
    log.info("wrote %s (%d rows)", out_path, len(df))

    # Aggregate boilerplate stats for the manifest.
    all_reasons: Counter = Counter()
    total_examined = 0
    total_rejected = 0
    for _, kept, n_rej, reasons in per_doc:
        all_reasons.update(reasons)
        total_rejected += n_rej
        total_examined += n_rej + len(kept)

    manifest: dict[str, Any] = {
        "phase": "P4",
        "oracle_model": args.oracle_model,
        "n_arxiv_member_candidates": int(len(docs)),
        "n_docs_with_valid_windows": int(len(per_doc)),
        "n_windows_per_doc_target": N_WINDOWS,
        "prefix_len_tokens": PREFIX_LEN,
        "suffix_len_tokens": SUFFIX_LEN,
        "default_fuzzy_threshold": args.fuzzy_threshold,
        "chosen_threshold": chosen_threshold,
        "threshold_note": threshold_note,
        "n_tier_d_members": int(df["is_tier_d_member"].sum()),
        "tier_d_qualifying_fraction": float(df["is_tier_d_member"].mean())
            if len(df) else 0.0,
        "boilerplate_filter_examined_windows": total_examined,
        "boilerplate_filter_rejected_windows": total_rejected,
        "boilerplate_rejection_breakdown": dict(all_reasons),
        "downstream_reference_for_tier_d_auc": "meta-llama/Meta-Llama-3-8B",
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    log.info("wrote %s/manifest.json", args.out_dir)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
