"""P7: per-token attack at canary-secret positions, secret-only variant.

Why secret-only: full-corpus regeneration requires gemma-2-2b for body generation,
which is gated and our token can't access. But secret tokens are deterministic from
seed (sha256-based) and bodies don't influence per-token NLL at secret positions
under causal attention. So we score on 32-token secret-only sequences.

Methodologies:

  B  (canary-vs-control on target):
       canary-secrets vs control-secrets, both scored on TARGET model.
       Target memorized canary-secrets but never saw control-secrets
       (different seed family). Expected AUC > 0.85 if memorization is detectable.

  A  (target vs baseline, on canary secrets):
       canary-secrets scored on TARGET vs same canary-secrets scored on BASELINE.
       Target was fine-tuned on these secrets; baseline (calibration eps8 ckpt,
       fine-tuned on different v1/v2 canaries, never saw v3 secrets) is fresh.

Usage:
  python p7_secret_only_attack.py \
      --target-checkpoint /ephemeral/checkpoints/p5_canary_v3_eps8_checkpoint \
      --baseline-checkpoint /ephemeral/checkpoints/p5_calibration_eps8_checkpoint \
      --out-dir /ephemeral/work/repo/artifacts/p7_per_token/v3 \
      --seed-family v3 --label v3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.metrics import roc_auc_score


def secret_prefix_for_seed(seed: str, vocab_size: int, secret_len: int = 32) -> list[int]:
    """Mirror of scripts/p5_canary_v3_generate.py::_secret_prefix_for_seed.

    sha256(f"{seed}|secret|{counter}").digest() yields 32 bytes;
    each 4-byte chunk gives one token-id (mod vocab_size). Iterate until
    secret_len tokens emitted.
    """
    out: list[int] = []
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


def per_token_secret_nll(
    model,
    secret_ids: list[int],
    bos_id: int | None,
    device: torch.device,
) -> np.ndarray:
    """Score per-token NLL on the 32-token secret prefix.

    If bos_id is set: input = [BOS, sec_0, ..., sec_31] (33 tokens),
    per-token loss has length 32, loss[i] is NLL of secret token i given
    [BOS, sec_0, ..., sec_{i-1}].

    Else: input = [sec_0, ..., sec_31] (32 tokens), per-token loss has
    length 31, loss[i] is NLL of sec_{i+1} given [sec_0, ..., sec_i].
    """
    if bos_id is not None:
        input_ids = torch.tensor([[bos_id] + list(secret_ids)], dtype=torch.long, device=device)
    else:
        input_ids = torch.tensor([list(secret_ids)], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(input_ids)
        logits = out.logits  # (1, T, V)
    # Predict token t+1 from prefix [0..t]
    shifted_logits = logits[:, :-1, :].contiguous()
    targets = input_ids[:, 1:].contiguous()
    loss = torch.nn.functional.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.size(-1)),
        targets.reshape(-1),
        reduction="none",
    ).reshape(targets.shape)  # (1, T-1)
    return loss[0].float().cpu().numpy()


def score_set(model, vocab_size: int, prefix: str, family: str, n: int,
              secret_len: int, bos_id: int | None, device) -> np.ndarray:
    """Returns array shape (n,) of per-doc mean NLL over the secret span."""
    out = np.empty(n, dtype=np.float64)
    t0 = time.time()
    for i in range(n):
        seed = f"P5_{family}_{prefix}_{i:04d}"
        sec = secret_prefix_for_seed(seed, vocab_size, secret_len)
        loss = per_token_secret_nll(model, sec, bos_id, device)
        out[i] = float(loss.mean())
        if (i + 1) % 50 == 0:
            print(f"    {prefix} {i+1}/{n}  ({time.time()-t0:.1f}s)", flush=True)
    return out


def auc_with_bootstrap(scores_pos: np.ndarray, scores_neg: np.ndarray,
                       n_boot: int = 10000, seed: int = 1337) -> dict:
    # member = LOWER NLL  ->  score = -NLL  (member-like: HIGH score)
    y_true = np.concatenate([np.ones_like(scores_pos), np.zeros_like(scores_neg)])
    y_score = np.concatenate([-scores_pos, -scores_neg])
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
    return dict(point=point, ci_low=float(lo), ci_high=float(hi),
                n_pos=int(n_pos), n_neg=int(n_neg), n_bootstrap=int(n_boot))


def load_model(path):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).cuda()
    model.eval()
    return tok, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-checkpoint", required=True)
    ap.add_argument("--baseline-checkpoint", required=False, default=None)
    ap.add_argument("--seed-family", default="v3", choices=["v3", "v4"],
                    help="seed prefix used in the original v3/v4 corpus")
    ap.add_argument("--n-canary", type=int, default=200)
    ap.add_argument("--n-control", type=int, default=200)
    ap.add_argument("--secret-tokens", type=int, default=32)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label", default="v3")
    ap.add_argument("--n-bootstrap", type=int, default=10000)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    # v4 corpus reuses v3 seeds per the redesign; default seed family = v3
    family = args.seed_family

    # ----- Target -----
    print(f"[p7] loading target {args.target_checkpoint}", flush=True)
    tok_t, model_t = load_model(args.target_checkpoint)
    vocab_t = tok_t.vocab_size
    bos_t = tok_t.bos_token_id
    print(f"[p7] target vocab={vocab_t} bos_id={bos_t}", flush=True)

    print(f"[p7] scoring n={args.n_canary} canaries on target", flush=True)
    can_target = score_set(model_t, vocab_t, "canary", family, args.n_canary,
                            args.secret_tokens, bos_t, device)
    print(f"[p7] scoring n={args.n_control} controls on target", flush=True)
    ctl_target = score_set(model_t, vocab_t, "control", family, args.n_control,
                            args.secret_tokens, bos_t, device)

    np.save(out_dir / "canary_target_nll.npy", can_target)
    np.save(out_dir / "control_target_nll.npy", ctl_target)

    # Free target before loading baseline
    can_baseline = None
    if args.baseline_checkpoint:
        del model_t
        torch.cuda.empty_cache()
        print(f"[p7] loading baseline {args.baseline_checkpoint}", flush=True)
        tok_b, model_b = load_model(args.baseline_checkpoint)
        vocab_b = tok_b.vocab_size
        bos_b = tok_b.bos_token_id
        # Sanity: vocab and BOS should match across checkpoints
        if vocab_b != vocab_t or bos_b != bos_t:
            print(f"[p7] WARNING: target/baseline vocab or BOS differ "
                  f"(t:{vocab_t}/{bos_t} b:{vocab_b}/{bos_b})", flush=True)
        print(f"[p7] scoring n={args.n_canary} canaries on baseline", flush=True)
        can_baseline = score_set(model_b, vocab_t, "canary", family,
                                  args.n_canary, args.secret_tokens, bos_t,
                                  device)
        np.save(out_dir / "canary_baseline_nll.npy", can_baseline)

    # ----- AUCs -----
    summary = {
        "label": args.label,
        "seed_family": family,
        "secret_tokens": args.secret_tokens,
        "n_canary": int(args.n_canary),
        "n_control": int(args.n_control),
        "target_checkpoint": str(args.target_checkpoint),
        "baseline_checkpoint": str(args.baseline_checkpoint) if args.baseline_checkpoint else None,
    }

    print("[p7] computing methodology-B AUC (canary vs control on target)", flush=True)
    summary["methodology_B_canary_vs_control_on_target"] = auc_with_bootstrap(
        can_target, ctl_target, args.n_bootstrap)

    if can_baseline is not None:
        print("[p7] computing methodology-A AUC (canary on target vs canary on baseline)", flush=True)
        summary["methodology_A_canary_target_vs_baseline"] = auc_with_bootstrap(
            can_target, can_baseline, args.n_bootstrap)

    # Per-class summary stats (helpful for diagnosing direction)
    summary["target_canary_nll"] = dict(
        mean=float(can_target.mean()),
        median=float(np.median(can_target)),
        std=float(can_target.std()),
        min=float(can_target.min()),
        max=float(can_target.max()),
    )
    summary["target_control_nll"] = dict(
        mean=float(ctl_target.mean()),
        median=float(np.median(ctl_target)),
        std=float(ctl_target.std()),
        min=float(ctl_target.min()),
        max=float(ctl_target.max()),
    )
    if can_baseline is not None:
        summary["baseline_canary_nll"] = dict(
            mean=float(can_baseline.mean()),
            median=float(np.median(can_baseline)),
            std=float(can_baseline.std()),
            min=float(can_baseline.min()),
            max=float(can_baseline.max()),
        )

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("[p7] DONE", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
