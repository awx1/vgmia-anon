"""P7 doc-mean reproduction sanity check.

Two parts:

  Part A: checkpoint integrity (rules out v3/v4 corruption independent of
  the corpus issue).

      Score a fixed natural-language string on v3, v4, calibration, then
      report per-doc NLL across each model. v3 and v4 should differ from
      calibration in a meaningful way (they were fine-tuned on different
      canaries with different DP noise paths).

  Part B: doc-mean canary-vs-control AUC reproduction with random-token
  bodies (since gemma-2-2b for body generation is gated).

      Build 200 canaries + 200 controls of 1024 tokens each:
        - secret prefix (positions 0-31): deterministic from seed
          (matches what v3 was fine-tuned on)
        - body (positions 32-1023): uniform-random tokens from vocab,
          seeded per doc (DOES NOT match the gemma-2-2b body v3 trained on)
      Score full doc on v3 and v4. Compute canary-vs-control doc-mean
      AUC + 95% CI.

      NOTE: published v3 ≈ 0.602 came from gemma-2-2b bodies. Random-body
      AUC is expected to be near chance because the body-conditional memorization
      cannot manifest. We compute and report regardless, so the user has
      evidence to interpret.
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


def secret_prefix_for_seed(seed, vocab_size, secret_len=32):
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


def random_body_for_seed(seed, vocab_size, body_len=992):
    sub = int(hashlib.sha256(f"{seed}|body|".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(sub)
    return rng.integers(0, vocab_size, body_len).tolist()


def doc_mean_nll(model, ids, device):
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(input_ids)
        logits = out.logits  # (1, T, V)
    shifted_logits = logits[:, :-1, :].contiguous()
    targets = input_ids[:, 1:].contiguous()
    loss = torch.nn.functional.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.size(-1)),
        targets.reshape(-1),
        reduction="none",
    ).reshape(targets.shape)
    return float(loss[0].float().mean().item())


def score_corpus(model, vocab_size, prefix, n, secret_len, body_len, device):
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        seed = f"P5_v3_{prefix}_{i:04d}"
        sec = secret_prefix_for_seed(seed, vocab_size, secret_len)
        body = random_body_for_seed(seed, vocab_size, body_len)
        ids = sec + body
        out[i] = doc_mean_nll(model, ids, device)
    return out


def auc_with_bootstrap(pos, neg, n_boot=10000, seed=1337):
    y = np.concatenate([np.ones_like(pos), np.zeros_like(neg)])
    s = np.concatenate([-pos, -neg])
    point = float(roc_auc_score(y, s))
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        ip = rng.integers(0, len(pos), len(pos))
        in_ = rng.integers(0, len(neg), len(neg))
        yb = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
        sb = np.concatenate([-pos[ip], -neg[in_]])
        boots[b] = roc_auc_score(yb, sb)
    return dict(point=point,
                ci_low=float(np.quantile(boots, 0.025)),
                ci_high=float(np.quantile(boots, 0.975)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v3", required=True)
    ap.add_argument("--v4", required=True)
    ap.add_argument("--calibration", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    summary = {"method": "random_body_docmean_reproduction",
               "n_canary": int(args.n), "n_control": int(args.n),
               "body_token_distribution": "uniform random over vocab"}

    # ---- Part A: checkpoint integrity on natural text ----
    print("[partA] checkpoint integrity sanity", flush=True)
    test_text = ("Recent advances in differentially private deep learning "
                 "have produced flagship models with formal privacy guarantees. "
                 "VaultGemma-1B is the first such release at billion-parameter scale. "
                 "We audit its document-level membership-inference behavior.")

    integrity = {}
    for label, path in [("v3", args.v3), ("v4", args.v4), ("calibration", args.calibration)]:
        print(f"  loading {label}", flush=True)
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).cuda()
        model.eval()
        ids = tok(test_text, add_special_tokens=False)["input_ids"]
        nll = doc_mean_nll(model, ids, device)
        integrity[label] = {"natural_text_doc_mean_nll": nll, "n_tokens": len(ids)}
        print(f"  {label}: doc_mean_nll={nll:.3f} n_tokens={len(ids)}", flush=True)
        if label == "v3":
            vocab = tok.vocab_size
            tok_v3 = tok
            keep_model = model
        else:
            del model
            torch.cuda.empty_cache()
    summary["checkpoint_integrity"] = integrity

    # ---- Part B: doc-mean random-body AUC on v3 + v4 ----
    print(f"[partB] scoring n={args.n} canaries on v3 (random body)", flush=True)
    can_v3 = score_corpus(keep_model, vocab, "canary", args.n, 32, 992, device)
    print(f"[partB] scoring n={args.n} controls on v3", flush=True)
    ctl_v3 = score_corpus(keep_model, vocab, "control", args.n, 32, 992, device)
    np.save(out_dir / "v3_canary_docmean.npy", can_v3)
    np.save(out_dir / "v3_control_docmean.npy", ctl_v3)
    del keep_model
    torch.cuda.empty_cache()

    print("[partB] loading v4", flush=True)
    model_v4 = AutoModelForCausalLM.from_pretrained(args.v4, torch_dtype=torch.bfloat16).cuda()
    model_v4.eval()
    print(f"[partB] scoring n={args.n} canaries on v4", flush=True)
    can_v4 = score_corpus(model_v4, vocab, "canary", args.n, 32, 992, device)
    print(f"[partB] scoring n={args.n} controls on v4", flush=True)
    ctl_v4 = score_corpus(model_v4, vocab, "control", args.n, 32, 992, device)
    np.save(out_dir / "v4_canary_docmean.npy", can_v4)
    np.save(out_dir / "v4_control_docmean.npy", ctl_v4)
    del model_v4

    summary["v3_canary_docmean_nll"] = dict(mean=float(can_v3.mean()), std=float(can_v3.std()))
    summary["v3_control_docmean_nll"] = dict(mean=float(ctl_v3.mean()), std=float(ctl_v3.std()))
    summary["v4_canary_docmean_nll"] = dict(mean=float(can_v4.mean()), std=float(can_v4.std()))
    summary["v4_control_docmean_nll"] = dict(mean=float(ctl_v4.mean()), std=float(ctl_v4.std()))
    summary["v3_doc_mean_AUC_random_body"] = auc_with_bootstrap(can_v3, ctl_v3)
    summary["v4_doc_mean_AUC_random_body"] = auc_with_bootstrap(can_v4, ctl_v4)
    summary["published_v3_doc_mean_AUC_LM_body"] = 0.602
    summary["published_v4_doc_mean_AUC_LM_body"] = 0.585
    summary["interpretation"] = (
        "Random-body methodology breaks the body-conditional memorization "
        "structure that produced the published v3 ≈ 0.602 signal. Chance-level "
        "AUC under random body does NOT indicate checkpoint corruption — "
        "it indicates the methodology variant cannot reproduce body-conditional "
        "memorization. Use checkpoint_integrity Part A to assess corruption."
    )

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({
        "v3_random_body_AUC": summary["v3_doc_mean_AUC_random_body"],
        "v4_random_body_AUC": summary["v4_doc_mean_AUC_random_body"],
        "natural_text_NLL_v3": integrity["v3"]["natural_text_doc_mean_nll"],
        "natural_text_NLL_v4": integrity["v4"]["natural_text_doc_mean_nll"],
        "natural_text_NLL_calibration": integrity["calibration"]["natural_text_doc_mean_nll"],
    }, indent=2))


if __name__ == "__main__":
    main()
