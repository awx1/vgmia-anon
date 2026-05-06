"""Diag 3: re-score the existing ε=8 tiebreaker checkpoint with three
audit signals — doc-mean NLL (sanity), Min-K% (Shi 2023), and Min-K%++
(Zhang 2024). No new fine-tune; reads the saved fine-tuned weights
from `artifacts/p5_calibration/eps8/checkpoint/`.

Output:
  artifacts/p5_calibration/diag3_rescore/scores.json
  reports/p5_diagnostic_log.md  (appended)

This is a framework-health check, NOT a calibration result. Per the
user's instruction (2026-04-30): if min-k AUC > 0.80, the framework
detects memorization with the right signal and we move to canary
redesign (Option B). If 0.55-0.80, halt and investigate. If < 0.55,
halt and surface — deeper problem.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from vgmia.signals import min_k_pct, min_k_pct_plus

DEVICE = "cuda:0"
SEED = 1337
N_BOOT = 10_000


@torch.inference_mode()
def score_doc(model, tokenizer, text: str, seq_len: int = 1024) -> dict:
    """Run a single forward pass on the first seq_len tokens of `text`
    and return three signals: doc-mean NLL, Min-K%, Min-K%++.
    """
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt",
                     truncation=True, max_length=seq_len)["input_ids"].to(DEVICE)
    if ids.shape[1] < 2:
        return {"nll_mean": float("nan"), "min_k_pct_20": float("nan"),
                "min_k_pct_plus_20": float("nan"), "n_tokens": int(ids.shape[1])}

    out = model(input_ids=ids, return_dict=True)
    logits = out.logits  # [1, T, V]

    # Per-token NLL (in nats). Shift here for the doc-mean / Min-K%
    # signals; min_k_pct_plus does its own shift internally so we
    # pass it the unshifted (ids, logits).
    shift_logits = logits[:, :-1, :].contiguous().float()  # [1, T-1, V]
    shift_labels = ids[:, 1:].contiguous()                  # [1, T-1]
    log_probs = torch.nn.functional.log_softmax(shift_logits, dim=-1)
    nll_per_tok = -log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)  # [1, T-1]

    # Doc-mean NLL.
    nll_mean = nll_per_tok.mean().item()

    # Min-K% (Shi 2023): mean of top-20% highest NLL tokens.
    min_k20 = min_k_pct(nll_per_tok, k=0.20).item()

    # Min-K%++ (Zhang 2024): vocab-normalized log-prob, bottom-20% mean.
    # Pass UNSHIFTED ids + logits — the function shifts internally.
    min_k20p = min_k_pct_plus(ids, logits, k=0.20).item()

    return {
        "nll_mean": float(nll_mean),
        "min_k_pct_20": float(min_k20),
        "min_k_pct_plus_20": float(min_k20p),
        "n_tokens": int(ids.shape[1]),
    }


def _bootstrap_auc(y_true, y_score, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = len(y_true)
    aucs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            aucs[i] = np.nan
            continue
        aucs[i] = roc_auc_score(y_true[idx], y_score[idx])
    aucs = aucs[~np.isnan(aucs)]
    auc_point = roc_auc_score(y_true, y_score)
    return float(auc_point), float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path,
                    default=Path("artifacts/p5_calibration/eps8/checkpoint"))
    ap.add_argument("--canary-parquet", type=Path,
                    default=Path("artifacts/p5_canary/canaries.parquet"))
    ap.add_argument("--control-parquet", type=Path,
                    default=Path("artifacts/p5_canary/controls.parquet"))
    ap.add_argument("--out-dir", type=Path,
                    default=Path("artifacts/p5_calibration/diag3_rescore"))
    ap.add_argument("--n-canary", type=int, default=200)
    ap.add_argument("--n-control", type=int, default=200)
    ap.add_argument("--seq-len", type=int, default=1024)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print(f"[diag3] loading checkpoint from {args.checkpoint}")
    tok = AutoTokenizer.from_pretrained("google/vaultgemma-1b")
    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint, torch_dtype=torch.bfloat16, device_map=DEVICE,
    )
    model.eval()

    df_c = pd.read_parquet(args.canary_parquet).head(args.n_canary)
    df_r = pd.read_parquet(args.control_parquet).head(args.n_control)
    print(f"[diag3] canary: {len(df_c)}  control: {len(df_r)}")

    results = {"canary": [], "control": []}
    for label, df in (("canary", df_c), ("control", df_r)):
        for i, row in enumerate(df.itertuples()):
            sig = score_doc(model, tok, row.text, seq_len=args.seq_len)
            results[label].append(sig)
            if (i + 1) % 50 == 0:
                print(f"[diag3] {label} {i+1}/{len(df)}")

    # Compute AUCs for each signal: canary as members (label=1).
    summary = {"checkpoint": str(args.checkpoint),
               "seq_len": args.seq_len,
               "n_canary": len(df_c), "n_control": len(df_r),
               "signals": {}}
    for sig_name in ("nll_mean", "min_k_pct_20", "min_k_pct_plus_20"):
        canary_scores = np.array([d[sig_name] for d in results["canary"]])
        control_scores = np.array([d[sig_name] for d in results["control"]])
        # Members tend to have LOWER NLL/Min-K%/Min-K%++ → use -score so
        # higher = more member-like (so AUC > 0.5 means signal works).
        y_true = np.concatenate([np.ones(len(canary_scores)),
                                  np.zeros(len(control_scores))])
        y_score = np.concatenate([-canary_scores, -control_scores])
        # Filter NaN.
        mask = np.isfinite(y_score)
        auc, lo, hi = _bootstrap_auc(y_true[mask], y_score[mask], N_BOOT, SEED)
        summary["signals"][sig_name] = {
            "auc": auc, "ci_lo": lo, "ci_hi": hi,
            "canary_mean": float(np.nanmean(canary_scores)),
            "control_mean": float(np.nanmean(control_scores)),
            "canary_minus_control": float(np.nanmean(canary_scores) -
                                            np.nanmean(control_scores)),
        }
        print(f"[diag3] {sig_name}: AUC={auc:.4f} [{lo:.4f}, {hi:.4f}]")

    out_path = args.out_dir / "scores.json"
    out_path.write_text(json.dumps({**summary, "per_doc": results}, indent=2))
    print(f"[diag3] wrote {out_path}")
    print(f"[diag3] summary written; min_k_pct_plus_20 AUC = "
          f"{summary['signals']['min_k_pct_plus_20']['auc']:.4f}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
