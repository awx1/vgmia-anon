"""P7: per-token attack at known canary-secret positions.

For each canary, scores per-token NLL over secret-prefix positions [1..secret_len-1]
(position 0 has no prefix, can't be scored under causal LM).

Outputs:
  - per-doc per-token-mean NLL on TARGET model (--target-checkpoint)
  - per-doc per-token-mean NLL on BASELINE model (--baseline-checkpoint, optional, methodology A)
  - per-doc doc-mean NLL on TARGET model (sanity check vs prior published values)
  - AUC + bootstrap 95% CI for:
       * Methodology A (before-vs-after, if --baseline-checkpoint given):
         canaries-on-target vs canaries-on-baseline
       * Methodology B (canary-vs-control on target):
         canaries vs controls per-token, both on target

Args:
  --target-checkpoint  path/HF id of the v3-or-v4 fine-tuned model
  --baseline-checkpoint  path/HF id of the released VaultGemma-1B (for methodology A)
  --canaries  parquet file with canary text
  --controls  parquet file with control text
  --secret-tokens  default 32
  --out-dir  where to write {scores.json, summary.json}
  --n-bootstrap  default 10000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.metrics import roc_auc_score


def per_position_secret_nll(
    text: str,
    model,
    tokenizer,
    secret_tokens: int = 32,
    max_length: int = 1024,
) -> dict:
    """Compute mean NLL over secret-prefix tokens, plus full-doc mean NLL.

    Off-by-one: per_token_loss[i] is the NLL of predicting token i+1 from the
    prefix of length i+1.  A 32-token secret occupying input positions [0..31]
    is scored via per_token_loss[0..30] (loss for predicting tokens [1..31]
    given prefixes [0..30]).  Token 0 itself has no prior context and cannot
    be scored under a causal LM.
    """
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
    input_ids = enc.input_ids.to(model.device)
    with torch.no_grad():
        out = model(input_ids)
        logits = out.logits  # (1, T, V)
    # Predict token t+1 from prefix [0..t]
    shifted_logits = logits[:, :-1, :].contiguous()  # (1, T-1, V)
    targets = input_ids[:, 1:].contiguous()           # (1, T-1)
    loss = torch.nn.functional.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.size(-1)),
        targets.reshape(-1),
        reduction="none",
    ).reshape(targets.shape)  # (1, T-1)
    # Secret tokens are at positions [0..secret_tokens-1] in the input.
    # Predicting token at position p (1<=p<secret_tokens) is loss[p-1].
    secret_loss_slice = loss[0, 0:secret_tokens - 1]  # (secret_tokens-1,)
    secret_mean_nll = secret_loss_slice.mean().item()
    full_mean_nll = loss[0].mean().item()
    return {
        "secret_mean_nll": secret_mean_nll,
        "full_mean_nll": full_mean_nll,
        "n_tokens": int(input_ids.shape[1]),
    }


def score_corpus(model, tokenizer, df: pd.DataFrame, secret_tokens: int) -> pd.DataFrame:
    rows = []
    t0 = time.time()
    for i, r in df.iterrows():
        s = per_position_secret_nll(r["text"], model, tokenizer, secret_tokens=secret_tokens)
        rows.append({
            "canary_id": r.get("canary_id", i),
            "seed": r.get("seed", ""),
            **s,
        })
        if (i + 1) % 50 == 0:
            print(f"  scored {i+1}/{len(df)} ({(time.time()-t0):.1f}s)", flush=True)
    return pd.DataFrame(rows)


def auc_with_bootstrap(scores_pos: np.ndarray, scores_neg: np.ndarray, n_boot: int, seed: int = 1337) -> dict:
    # Member = LOWER NLL → score for AUC = -NLL (so members score higher).
    # Convention: roc_auc_score(y_true, y_score) where y_score is "membership probability".
    y_true = np.concatenate([np.ones_like(scores_pos), np.zeros_like(scores_neg)])
    y_score = np.concatenate([-scores_pos, -scores_neg])  # negate so member-low-NLL -> high score
    point = float(roc_auc_score(y_true, y_score))
    rng = np.random.default_rng(seed)
    n_pos = len(scores_pos)
    n_neg = len(scores_neg)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        ip = rng.integers(0, n_pos, n_pos)
        in_ = rng.integers(0, n_neg, n_neg)
        sp = scores_pos[ip]
        sn = scores_neg[in_]
        y = np.concatenate([np.ones(n_pos), np.zeros(n_neg)])
        s = np.concatenate([-sp, -sn])
        boots[b] = roc_auc_score(y, s)
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {
        "point": point,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_pos": int(n_pos),
        "n_neg": int(n_neg),
        "n_bootstrap": int(n_boot),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-checkpoint", required=True)
    ap.add_argument("--baseline-checkpoint", default=None, help="Optional: for methodology A (before-vs-after)")
    ap.add_argument("--canaries", required=True)
    ap.add_argument("--controls", required=True)
    ap.add_argument("--secret-tokens", type=int, default=32)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    ap.add_argument("--label", default="run")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[p7] loading canaries from {args.canaries}", flush=True)
    canaries_df = pd.read_parquet(args.canaries)
    print(f"[p7] loading controls from {args.controls}", flush=True)
    controls_df = pd.read_parquet(args.controls)
    print(f"[p7] n_canaries={len(canaries_df)} n_controls={len(controls_df)}", flush=True)

    # Score canaries + controls on TARGET model (methodology B + sanity)
    print(f"[p7] loading target {args.target_checkpoint}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.target_checkpoint)
    model = AutoModelForCausalLM.from_pretrained(args.target_checkpoint, torch_dtype=torch.bfloat16).cuda()
    model.eval()
    print("[p7] scoring canaries on target", flush=True)
    can_target = score_corpus(model, tok, canaries_df, args.secret_tokens)
    print("[p7] scoring controls on target", flush=True)
    ctl_target = score_corpus(model, tok, controls_df, args.secret_tokens)

    # Write per-doc scores
    can_target["model"] = "target"
    can_target["doc_class"] = "canary"
    ctl_target["model"] = "target"
    ctl_target["doc_class"] = "control"
    can_target.to_parquet(out_dir / "canary_target_scores.parquet")
    ctl_target.to_parquet(out_dir / "control_target_scores.parquet")

    # Methodology A: also score canaries on BASELINE model
    can_baseline = None
    if args.baseline_checkpoint:
        del model
        torch.cuda.empty_cache()
        print(f"[p7] loading baseline {args.baseline_checkpoint}", flush=True)
        tok_b = AutoTokenizer.from_pretrained(args.baseline_checkpoint)
        model_b = AutoModelForCausalLM.from_pretrained(args.baseline_checkpoint, torch_dtype=torch.bfloat16).cuda()
        model_b.eval()
        print("[p7] scoring canaries on baseline", flush=True)
        can_baseline = score_corpus(model_b, tok_b, canaries_df, args.secret_tokens)
        can_baseline["model"] = "baseline"
        can_baseline["doc_class"] = "canary"
        can_baseline.to_parquet(out_dir / "canary_baseline_scores.parquet")
        del model_b
        torch.cuda.empty_cache()

    # AUCs
    summary = {"label": args.label, "secret_tokens": args.secret_tokens}

    # Methodology B: canary-vs-control on target, per-token at secret
    print("[p7] computing methodology-B AUC (per-token-at-secret, canary vs control on target)", flush=True)
    summary["methodology_B_per_token_secret"] = auc_with_bootstrap(
        can_target["secret_mean_nll"].to_numpy(),
        ctl_target["secret_mean_nll"].to_numpy(),
        args.n_bootstrap,
    )

    # Methodology A: canary-on-target vs canary-on-baseline, per-token at secret
    if can_baseline is not None:
        print("[p7] computing methodology-A AUC (per-token-at-secret, canary on target vs canary on baseline)", flush=True)
        summary["methodology_A_per_token_secret"] = auc_with_bootstrap(
            can_target["secret_mean_nll"].to_numpy(),
            can_baseline["secret_mean_nll"].to_numpy(),
            args.n_bootstrap,
        )

    # Sanity: doc-mean NLL canary vs control on target (should match published validator)
    print("[p7] computing doc-mean NLL canary-vs-control AUC (sanity check)", flush=True)
    summary["sanity_doc_mean_nll"] = auc_with_bootstrap(
        can_target["full_mean_nll"].to_numpy(),
        ctl_target["full_mean_nll"].to_numpy(),
        args.n_bootstrap,
    )

    # Per-class summary stats
    summary["target_canary_secret_nll"] = {
        "mean": float(can_target["secret_mean_nll"].mean()),
        "median": float(can_target["secret_mean_nll"].median()),
        "std": float(can_target["secret_mean_nll"].std()),
    }
    summary["target_control_secret_nll"] = {
        "mean": float(ctl_target["secret_mean_nll"].mean()),
        "median": float(ctl_target["secret_mean_nll"].median()),
        "std": float(ctl_target["secret_mean_nll"].std()),
    }
    if can_baseline is not None:
        summary["baseline_canary_secret_nll"] = {
            "mean": float(can_baseline["secret_mean_nll"].mean()),
            "median": float(can_baseline["secret_mean_nll"].median()),
            "std": float(can_baseline["secret_mean_nll"].std()),
        }

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("[p7] DONE", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
