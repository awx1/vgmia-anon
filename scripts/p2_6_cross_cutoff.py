"""
P2.6 — Cross-cutoff ref-diff sanity check on the arxiv signal.

Question we are answering:
  The arxiv ref_diff gap of -0.375 nats was computed against Gemma-2-2B,
  which shares VaultGemma's ~June-2024 data cutoff. Any pre/post-cutoff
  *content* shift (LLM-influenced prose, topical drift, citation-style
  changes) would appear identically in both models and survive subtraction.

  We need a reference model with a DIFFERENT cutoff. If the arxiv ref_diff
  gap survives subtraction with such a model, it is membership-shaped.
  If it collapses, the signal is content drift between pre- and
  post-cutoff arxiv, not membership.

Reference models (in order of preference):
  - meta-llama/Meta-Llama-3-8B  (cutoff ~March 2023, before our split)
  - mistralai/Mistral-7B-v0.3   (different mixture, different cutoff)

  Llama-3-8B is the stronger control: its cutoff PRECEDES our 2024-04-01
  member boundary, so it has not seen any of our non-members AND only a
  subset of our members. Any member-vs-nonmember ref_diff under Llama-3
  reference is NOT a function of the (members-trained vs nonmembers-not)
  asymmetry, so it isolates content shift.

What we compute:
  1. Per-chunk Llama-3 nll_mean on the SAME arxiv chunks already in
     artifacts/p2_signals (no re-chunking, no re-tokenization mismatch).
     Llama-3 has its own tokenizer — we re-tokenize the chunk's TEXT,
     not its token ids.
  2. Two new ref-diff signals on arxiv:
       vg_minus_llama3   = vg_nll - llama3_nll
       g2_minus_llama3   = gemma2_2b_nll - llama3_nll   # content-only baseline
  3. Member vs. non-member gap on each, with bootstrap CIs at the
     document level (resample documents, average chunk-NLLs within doc).

Decision rule:
  Let raw         = vg_nll member-nonmember gap                     (= -0.44 nats baseline)
  Let ref_g2      = (vg - g2) member-nonmember gap                  (= -0.375)
  Let ref_llama3  = (vg - llama3) member-nonmember gap              (= ?)
  Let g2_llama3   = (g2 - llama3) member-nonmember gap              (= ? ; content-only)

  If ref_llama3 is large and negative AND g2_llama3 is near zero:
      → arxiv signal is membership-shaped, both controls agree, pivot to
        original framing with confidence.
  If ref_llama3 collapses to ~0 AND g2_llama3 is also ~0:
      → ref_g2 was a phantom — the cutoff-shared distribution shift
        cancelled in g2 ref-diff but Llama-3 reveals there's no real
        gap. STOP, do not run P3. Re-think the corpus.
  If ref_llama3 collapses AND g2_llama3 mirrors ref_g2 in magnitude:
      → the -0.375 was content drift (Llama-3 also finds members easier
        because pre-cutoff arxiv prose is just easier text). STOP.
  If ref_llama3 stays negative but smaller in magnitude than ref_g2:
      → partial confound. Some of the -0.375 is membership, some is
        cutoff-correlated content drift. Reportable but headline number
        is ref_llama3 in the paper, not ref_g2.

Compute budget:
  Llama-3-8B in bf16 on A100-80GB at batch 4: ~25 chunks/sec.
  ~9000 arxiv chunks (members+nonmembers) → ~6 min. Negligible.

Run:
  python scripts/p2_6_cross_cutoff.py \\
      --signals-dir artifacts/p2_signals \\
      --corpus-dir artifacts/p1_corpus \\
      --out-dir artifacts/p2_6_cross_cutoff \\
      --ref-model meta-llama/Meta-Llama-3-8B
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("p2_6")


# -------------------------- corpus / chunk loading --------------------------

def load_arxiv_chunks(corpus_dir: Path) -> pd.DataFrame:
    """Pull arxiv chunk text from the P1 corpus."""
    docs = pd.read_parquet(corpus_dir / "documents.parquet")
    chunks = pd.read_parquet(corpus_dir / "chunks.parquet")

    arxiv_docs = docs[docs["source"] == "arxiv"][["doc_id", "split", "text"]]
    log.info("arxiv docs in corpus: %d", len(arxiv_docs))

    arxiv_chunks = chunks.merge(arxiv_docs[["doc_id", "split"]], on="doc_id", how="inner")
    log.info("arxiv chunks: %d", len(arxiv_chunks))

    if "text" not in arxiv_chunks.columns and "token_ids" not in arxiv_chunks.columns:
        raise ValueError(
            "chunks.parquet has neither 'text' nor 'token_ids'. "
            "Need text to re-tokenize for Llama-3."
        )

    if "text" not in arxiv_chunks.columns:
        # P1 stored token_ids using the VaultGemma (Gemma) tokenizer. We must
        # detokenize to text so Llama-3 can re-tokenize. The Gemma tokenizer
        # decode is lossless for byte-level inputs but introduces minor
        # whitespace differences — acceptable for an NLL comparison at the
        # nat scale we care about.
        log.info("Reconstructing chunk text from token_ids via Gemma tokenizer")
        from transformers import AutoTokenizer as _AT
        gemma_tok = _AT.from_pretrained("google/vaultgemma-1b")
        arxiv_chunks["text"] = arxiv_chunks["token_ids"].apply(
            lambda ids: gemma_tok.decode(ids, skip_special_tokens=True)
        )
    return arxiv_chunks[["doc_id", "chunk_idx", "split", "text"]].reset_index(drop=True)


# ------------------------- Llama-3 NLL extraction ---------------------------

class ChunkTextDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int = 1024):
        self.df = df.reset_index(drop=True)
        self.tok = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # Re-tokenize TEXT with Llama-3's tokenizer. Llama-3 has BOS=128000.
        # We deliberately do NOT add a BOS — VaultGemma signals were computed
        # without one mid-document, so we keep the comparison fair.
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


def collate_left_pad(batch, pad_id: int):
    """Right-pad with attention masks. Causal LM, so right-pad is fine."""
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


@torch.inference_mode()
def compute_llama3_nll(
    df: pd.DataFrame,
    model_name: str,
    batch_size: int = 4,
    max_len: int = 1024,
) -> pd.DataFrame:
    """Compute mean per-token NLL for each chunk under the reference model."""
    if "HF_TOKEN" not in os.environ:
        raise RuntimeError(
            "HF_TOKEN not set. Llama-3 is gated; set HF_TOKEN with terms accepted."
        )

    log.info("Loading reference model: %s", model_name)
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    model.eval()

    ds = ChunkTextDataset(df, tok, max_len=max_len)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=lambda b: collate_left_pad(b, pad_id=tok.pad_token_id),
    )

    rows = []
    torch.backends.cuda.matmul.allow_tf32 = True

    for batch in tqdm(loader, desc="ref NLL"):
        ids = batch["input_ids"].to("cuda:0", non_blocking=True)
        attn = batch["attention_mask"].to("cuda:0", non_blocking=True)
        out = model(input_ids=ids, attention_mask=attn)
        logits = out.logits  # (B, T, V), bf16

        # Shift for causal LM: predict ids[:, 1:] from logits[:, :-1, :].
        shift_logits = logits[:, :-1, :].float()
        shift_labels = ids[:, 1:]
        shift_attn = attn[:, 1:]

        # Per-token NLL.
        log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
        token_nll = -log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
        # Mean over real (non-pad) tokens, per row.
        denom = shift_attn.sum(dim=-1).clamp(min=1)
        nll_mean = (token_nll * shift_attn).sum(dim=-1) / denom

        for i in range(len(batch["doc_ids"])):
            rows.append(
                {
                    "doc_id": batch["doc_ids"][i],
                    "chunk_idx": batch["chunk_idxs"][i],
                    "ref_nll_llama3": float(nll_mean[i].item()),
                    "n_tokens_llama3": int(denom[i].item()) + 1,
                }
            )

    out_df = pd.DataFrame(rows)
    log.info("Llama-3 NLL computed for %d chunks", len(out_df))
    log.info(
        "Llama-3 NLL stats: mean=%.3f, std=%.3f, min=%.3f, max=%.3f",
        out_df["ref_nll_llama3"].mean(),
        out_df["ref_nll_llama3"].std(),
        out_df["ref_nll_llama3"].min(),
        out_df["ref_nll_llama3"].max(),
    )
    return out_df


# -------------------------- bootstrap doc-level gap -------------------------

def doc_level_gap(
    df: pd.DataFrame,
    signal_col: str,
    n_boot: int = 5000,
    seed: int = 0,
) -> dict:
    """
    Aggregate chunk signal to doc-level by mean, then compute member-nonmember
    mean gap with a document-resampling bootstrap. Doc-level resampling (not
    chunk-level) is the correct unit since chunks within a doc are correlated.
    """
    rng = np.random.default_rng(seed)
    doc = df.groupby(["doc_id", "is_member"], as_index=False)[signal_col].mean()
    members = doc.loc[doc["is_member"], signal_col].to_numpy()
    nonmembers = doc.loc[~doc["is_member"], signal_col].to_numpy()
    point = float(members.mean() - nonmembers.mean())

    boot_gaps = np.empty(n_boot, dtype=np.float64)
    nm_n, nnm_n = members.size, nonmembers.size
    for b in range(n_boot):
        m = members[rng.integers(0, nm_n, size=nm_n)]
        nm = nonmembers[rng.integers(0, nnm_n, size=nnm_n)]
        boot_gaps[b] = m.mean() - nm.mean()
    lo, hi = np.percentile(boot_gaps, [2.5, 97.5])
    return {
        "signal": signal_col,
        "n_member_docs": int(nm_n),
        "n_nonmember_docs": int(nnm_n),
        "gap": point,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "boot_std": float(boot_gaps.std(ddof=1)),
    }


# ----------------------------------- main -----------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--signals-dir", type=Path, default=Path("artifacts/p2_signals"))
    ap.add_argument("--corpus-dir", type=Path, default=Path("artifacts/p1_corpus"))
    ap.add_argument("--out-dir", type=Path, default=Path("artifacts/p2_6_cross_cutoff"))
    ap.add_argument("--ref-model", type=str, default="meta-llama/Meta-Llama-3-8B")
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load existing signals (vg + g2) for arxiv only.
    vg = pd.concat(
        [pd.read_parquet(p) for p in sorted((args.signals_dir / "vaultgemma").glob("shard_*.parquet"))],
        ignore_index=True,
    )
    g2 = pd.concat(
        [pd.read_parquet(p) for p in sorted((args.signals_dir / "gemma2_2b").glob("shard_*.parquet"))],
        ignore_index=True,
    )
    g2 = g2.rename(columns={"nll_mean": "ref_nll_g2"})[["doc_id", "chunk_idx", "ref_nll_g2"]]

    arxiv_chunks = load_arxiv_chunks(args.corpus_dir)
    log.info("arxiv chunk universe: %d", len(arxiv_chunks))

    # 2. Llama-3 pass.
    cache_path = args.out_dir / "llama3_nll.parquet"
    if cache_path.exists():
        log.info("Cache hit: %s", cache_path)
        l3 = pd.read_parquet(cache_path)
    else:
        l3 = compute_llama3_nll(arxiv_chunks, args.ref_model, batch_size=args.batch_size)
        l3.to_parquet(cache_path, index=False)

    # 3. Join everything on (doc_id, chunk_idx) and restrict to arxiv.
    df = (
        arxiv_chunks[["doc_id", "chunk_idx", "split"]]
        .merge(vg[["doc_id", "chunk_idx", "nll_mean"]], on=["doc_id", "chunk_idx"], how="inner")
        .merge(g2, on=["doc_id", "chunk_idx"], how="inner")
        .merge(l3[["doc_id", "chunk_idx", "ref_nll_llama3"]], on=["doc_id", "chunk_idx"], how="inner")
    )
    log.info("Joined arxiv chunks (vg ∩ g2 ∩ llama3): %d", len(df))

    # is_member flag.
    df["is_member"] = df["split"].map(
        lambda s: True if s in {"member_candidate", "member"} else False
    )

    # 4. Compute four ref-diff signals.
    df["raw_vg"] = df["nll_mean"]
    df["ref_g2"] = df["nll_mean"] - df["ref_nll_g2"]
    df["ref_llama3"] = df["nll_mean"] - df["ref_nll_llama3"]
    df["g2_minus_llama3"] = df["ref_nll_g2"] - df["ref_nll_llama3"]  # content-only

    # 5. Doc-level bootstrap gaps.
    results = []
    for col in ["raw_vg", "ref_g2", "ref_llama3", "g2_minus_llama3"]:
        results.append(doc_level_gap(df, col))
    res_df = pd.DataFrame(results)

    out_path = args.out_dir / "results.json"
    out_path.write_text(
        json.dumps(
            {
                "ref_model": args.ref_model,
                "n_arxiv_chunks_joined": int(len(df)),
                "results": results,
            },
            indent=2,
            default=str,
        )
    )
    res_df.to_parquet(args.out_dir / "results.parquet", index=False)
    log.info("Wrote %s", out_path)

    # 6. Decision summary.
    print("\n" + "=" * 75)
    print("CROSS-CUTOFF REF-DIFF SUMMARY (arxiv, document-level mean aggregation)")
    print("=" * 75)
    print(f"{'signal':<20} {'gap':>10} {'95% CI':>22} {'N_m':>6} {'N_nm':>6}")
    print("-" * 75)
    for r in results:
        ci = f"[{r['ci95_lo']:+.3f}, {r['ci95_hi']:+.3f}]"
        print(
            f"{r['signal']:<20} {r['gap']:>+10.3f} {ci:>22} "
            f"{r['n_member_docs']:>6d} {r['n_nonmember_docs']:>6d}"
        )

    # Decision logic.
    g_raw = next(r for r in results if r["signal"] == "raw_vg")["gap"]
    g_g2 = next(r for r in results if r["signal"] == "ref_g2")["gap"]
    g_l3 = next(r for r in results if r["signal"] == "ref_llama3")["gap"]
    g_content = next(r for r in results if r["signal"] == "g2_minus_llama3")["gap"]

    print("\n" + "-" * 75)
    print("INTERPRETATION")
    print("-" * 75)

    # Heuristic thresholds.
    SIGNAL_THRESH = -0.05   # gap more negative than this is "membership-like"
    NULL_THRESH = 0.03      # |gap| < this is "near zero"

    if g_l3 < SIGNAL_THRESH and abs(g_content) < NULL_THRESH:
        verdict = "CONFIRMED — membership signal survives cross-cutoff control."
        action = "Proceed to P3 with the original framing."
    elif abs(g_l3) < NULL_THRESH and abs(g_content) < NULL_THRESH:
        verdict = "PHANTOM — both controls agree the gap is near zero. ref_g2 was misleading."
        action = "STOP. Re-examine corpus. Do not run P3."
    elif abs(g_l3) < NULL_THRESH and g_content < SIGNAL_THRESH:
        verdict = "CONTENT DRIFT — Llama-3 also finds pre-cutoff arxiv easier; not membership."
        action = "STOP. Re-examine corpus. Do not run P3."
    elif SIGNAL_THRESH <= g_l3 < NULL_THRESH * -1 and g_content < -NULL_THRESH:
        verdict = "PARTIAL CONFOUND — some membership signal, some content drift."
        action = "Proceed to P3 but report ref_llama3 as the headline gap, not ref_g2."
    else:
        verdict = "AMBIGUOUS — gaps don't fit a clean pattern."
        action = "Manual inspection required before P3."

    print(f"  raw vg gap        : {g_raw:+.3f}")
    print(f"  vg - g2 gap       : {g_g2:+.3f}    (cutoff-shared control)")
    print(f"  vg - llama3 gap   : {g_l3:+.3f}    (cross-cutoff control — KEY)")
    print(f"  g2 - llama3 gap   : {g_content:+.3f}    (content-drift baseline)")
    print()
    print(f"  Verdict : {verdict}")
    print(f"  Action  : {action}")


if __name__ == "__main__":
    main()
