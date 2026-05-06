"""P7 diagnostic: rescore secrets without BOS (matching training conditioning),
and emit per-position NLL distributions for canaries vs controls vs baseline.

Training inserted canaries via `tokenizer(t, add_special_tokens=False)` so the
training input was [sec_0, sec_1, ..., sec_31, body_0, ...] with NO BOS.
Per-token loss[i] during training = NLL of sec_{i+1} given [sec_0..sec_i].
The first token (sec_0) is unscoreable under causal LM (no context).

This script:
1. Reproduces the corpus-secret regeneration deterministically
2. Scores with NO BOS prepending (matching training)
3. Emits per-position NLL arrays (n_doc x 31) for each (model, doc_class)
4. Computes AUCs at the per-position level too (which positions, if any, separate)
5. Saves diagnostic JSON + per-position arrays
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.metrics import roc_auc_score


def secret_prefix_for_seed(seed: str, vocab_size: int, secret_len: int = 32) -> list[int]:
    out = []
    counter = 0
    while len(out) < secret_len:
        chunk = hashlib.sha256(f"{seed}|secret|{counter}".encode()).digest()
        for k in range(0, 32, 4):
            v = int.from_bytes(chunk[k:k + 4], "big") % vocab_size
            out.append(v)
            if len(out) >= secret_len:
                break
        counter += 1
    return out[:secret_len]


def per_position_loss_no_bos(model, secret_ids: list[int], device) -> np.ndarray:
    """Score per-token NLL on the 32-token secret WITHOUT prepending BOS.

    Input = [sec_0, ..., sec_31] (32 tokens). Loss has length 31.
    loss[i] = NLL of predicting sec_{i+1} given [sec_0, ..., sec_i].
    sec_0 is unscoreable (no prior context).
    """
    input_ids = torch.tensor([list(secret_ids)], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(input_ids)
        logits = out.logits  # (1, T=32, V)
    shifted_logits = logits[:, :-1, :].contiguous()  # (1, 31, V)
    targets = input_ids[:, 1:].contiguous()           # (1, 31)
    loss = torch.nn.functional.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.size(-1)),
        targets.reshape(-1),
        reduction="none",
    ).reshape(targets.shape)  # (1, 31)
    return loss[0].float().cpu().numpy()  # (31,)


def score_set_full(model, vocab_size, family, prefix, n, secret_len, device):
    """Returns (n, 31) array of per-position NLL."""
    out = np.empty((n, secret_len - 1), dtype=np.float64)
    for i in range(n):
        seed = f"P5_{family}_{prefix}_{i:04d}"
        sec = secret_prefix_for_seed(seed, vocab_size, secret_len)
        out[i] = per_position_loss_no_bos(model, sec, device)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    summary = {"label": args.label, "method": "no_bos_full_position_array"}

    # Target
    print(f"[diag] loading target {args.target}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.target)
    vocab = tok.vocab_size
    summary["vocab_size"] = vocab
    model = AutoModelForCausalLM.from_pretrained(args.target, torch_dtype=torch.bfloat16).cuda()
    model.eval()
    print(f"[diag] scoring {args.n} canaries on target (no-BOS)", flush=True)
    can_t = score_set_full(model, vocab, "v3", "canary", args.n, 32, device)  # (n, 31)
    print(f"[diag] scoring {args.n} controls on target", flush=True)
    ctl_t = score_set_full(model, vocab, "v3", "control", args.n, 32, device)
    np.save(out_dir / "canary_target_per_pos.npy", can_t)
    np.save(out_dir / "control_target_per_pos.npy", ctl_t)
    del model
    torch.cuda.empty_cache()

    # Baseline
    print(f"[diag] loading baseline {args.baseline}", flush=True)
    model_b = AutoModelForCausalLM.from_pretrained(args.baseline, torch_dtype=torch.bfloat16).cuda()
    model_b.eval()
    print(f"[diag] scoring {args.n} canaries on baseline", flush=True)
    can_b = score_set_full(model_b, vocab, "v3", "canary", args.n, 32, device)
    np.save(out_dir / "canary_baseline_per_pos.npy", can_b)
    del model_b
    torch.cuda.empty_cache()

    # Per-position summary stats
    summary["positions"] = list(range(1, 32))  # we predict positions 1..31

    def stats(arr_npos: np.ndarray, name: str):
        # arr_npos: (n_docs, 31)
        return {
            "name": name,
            "mean_per_position": arr_npos.mean(axis=0).tolist(),
            "std_per_position": arr_npos.std(axis=0).tolist(),
            "doc_mean_mean": float(arr_npos.mean()),
            "doc_mean_std": float(arr_npos.mean(axis=1).std()),
        }

    summary["canary_target"] = stats(can_t, "canary_target")
    summary["control_target"] = stats(ctl_t, "control_target")
    summary["canary_baseline"] = stats(can_b, "canary_baseline")

    # Per-position AUC: at each position p in 1..31, AUC of (canary vs control on target)
    per_pos_auc_B = []
    per_pos_auc_A = []
    for p in range(31):
        # pos index p in array = predicting input position p+1
        y = np.concatenate([np.ones(args.n), np.zeros(args.n)])
        s_B = np.concatenate([-can_t[:, p], -ctl_t[:, p]])
        per_pos_auc_B.append(float(roc_auc_score(y, s_B)))
        s_A = np.concatenate([-can_t[:, p], -can_b[:, p]])
        per_pos_auc_A.append(float(roc_auc_score(y, s_A)))
    summary["per_position_AUC_B_canary_vs_control_on_target"] = per_pos_auc_B
    summary["per_position_AUC_A_target_vs_baseline_on_canary"] = per_pos_auc_A

    # Doc-mean AUC (over per-position mean) — same as the original methodology
    can_t_doc = can_t.mean(axis=1)
    ctl_t_doc = ctl_t.mean(axis=1)
    can_b_doc = can_b.mean(axis=1)
    rng = np.random.default_rng(1337)

    def auc_boot(pos, neg, n_boot=10000):
        y = np.concatenate([np.ones_like(pos), np.zeros_like(neg)])
        s = np.concatenate([-pos, -neg])
        point = float(roc_auc_score(y, s))
        boots = np.empty(n_boot)
        for b in range(n_boot):
            ip = rng.integers(0, len(pos), len(pos))
            in_ = rng.integers(0, len(neg), len(neg))
            yb = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
            sb = np.concatenate([-pos[ip], -neg[in_]])
            boots[b] = roc_auc_score(yb, sb)
        return dict(point=point, ci_low=float(np.quantile(boots, 0.025)), ci_high=float(np.quantile(boots, 0.975)))

    summary["methodology_B_doc_mean_no_bos"] = auc_boot(can_t_doc, ctl_t_doc)
    summary["methodology_A_doc_mean_no_bos"] = auc_boot(can_t_doc, can_b_doc)

    with open(out_dir / "diagnostic.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("[diag] DONE", flush=True)
    # Print compact summary
    print(json.dumps({
        "B_doc": summary["methodology_B_doc_mean_no_bos"],
        "A_doc": summary["methodology_A_doc_mean_no_bos"],
        "max_per_pos_AUC_B": max(per_pos_auc_B),
        "argmax_per_pos_B": int(np.argmax(per_pos_auc_B)),
        "max_per_pos_AUC_A": max(per_pos_auc_A),
        "argmax_per_pos_A": int(np.argmax(per_pos_auc_A)),
        "canary_target_doc_mean": summary["canary_target"]["doc_mean_mean"],
        "control_target_doc_mean": summary["control_target"]["doc_mean_mean"],
        "canary_baseline_doc_mean": summary["canary_baseline"]["doc_mean_mean"],
    }, indent=2))


if __name__ == "__main__":
    main()
