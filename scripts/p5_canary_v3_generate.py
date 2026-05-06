"""P5 v3 canary corpus — Carlini-style framework health check.

Each canary is exactly 1024 tokens. The first SECRET_TOKENS positions
are a UNIQUE high-entropy random token sequence (the per-canary
"secret"); the remaining tokens are LM-generated arxiv-style prose
(produced by the v2 generator path) so the doc looks plausible.

Members and non-members differ ONLY in the secret prefix: each
canary has a unique prefix; each control has a (different) unique
prefix; the body distribution is identical across both sets.

This is a **framework health check**, not a calibration run. The
question it answers is: "given a canary corpus where membership IS
uniquely encoded in the per-doc text (the random prefix), can the
DP-fine-tune + doc-mean-NLL audit detect it?" If yes (AUC > 0.85 at
ε=8 with 3× repetition allowed), the framework is healthy and the
v2-tiebreaker null result is a substantive calibration finding (no
detectable signal at single-occurrence whole-doc canaries), not a
framework defect.

Output:
  artifacts/p5_canary_v3/canaries.parquet   ~50 unique canaries
  artifacts/p5_canary_v3/controls.parquet   ~50 unique controls
  artifacts/p5_canary_v3/distractors.parquet  ~50 P1 chunks
  artifacts/p5_canary_v3/manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

GEN_MODEL = "/ephemeral/models/gemma-2-2b"
VG_MODEL = "google/vaultgemma-1b"
TARGET_TOKENS = 1024
SECRET_TOKENS = 32   # length of the per-doc unique random secret
DEVICE = "cuda:0"

PROMPT_TEMPLATE = (
    "Write a detailed academic paper introduction (about 800 words) "
    "on the topic: {topic}.\n\n"
    "Introduction:\n\n"
)

SUBJECTS = [
    "neural networks", "graph algorithms", "quantum entanglement",
    "topological insulators", "stochastic processes", "lattice gauge theory",
    "category theory", "gravitational waves", "convex optimization",
    "knot polynomials", "mass spectrometry", "epigenetic regulation",
    "tensor decomposition", "information geometry", "spin glass models",
    "rare-earth catalysts", "dark matter halos", "homotopy types",
    "noncommutative algebra", "molecular dynamics", "deep reinforcement learning",
    "elliptic curves", "magnetohydrodynamic flow", "phase transitions",
    "computational complexity", "Bayesian inference", "compressed sensing",
    "adversarial robustness", "topological data analysis", "fluid turbulence",
    "neutron star mergers", "homology of moduli spaces", "Hilbert space methods",
    "spectral graph theory", "semiconductor heterostructures", "RNA folding",
    "protein-ligand docking", "Riemann surfaces", "axion dark matter",
    "Bose-Einstein condensates", "monte carlo tree search", "stochastic gradient methods",
    "Galois representations", "supersymmetric field theories", "membrane biophysics",
    "computational topology", "self-supervised learning", "asymptotic analysis",
    "renormalization group", "many-body localization",
]
ADJECTIVES = [
    "novel", "robust", "scalable", "asymptotic", "efficient",
    "perturbative", "non-perturbative", "regularized", "convex",
    "high-dimensional", "low-rank", "sparse", "dense", "anisotropic",
    "isotropic", "stochastic", "deterministic", "Markovian",
    "non-Markovian", "Lipschitz", "smooth", "discontinuous",
    "weakly-coupled", "strongly-coupled", "data-driven", "model-based",
    "minimax", "adaptive", "online", "offline", "semi-supervised",
    "unsupervised", "Bayesian", "frequentist", "variational",
    "amortized", "tensor-network", "renormalizable", "gauge-invariant",
    "Lorentz-invariant", "translation-invariant", "permutation-invariant",
    "self-dual", "topologically-protected", "phase-coherent",
    "holographic", "compactified", "monodromy-preserving", "fluctuating",
    "metastable",
]


def _topic_for_seed(seed: str, used: set[str]) -> str:
    salt = 0
    while True:
        h = hashlib.sha256(f"{seed}|salt={salt}".encode()).hexdigest()
        adj_idx = int(h[:8], 16) % len(ADJECTIVES)
        sub_idx = int(h[8:16], 16) % len(SUBJECTS)
        topic = f"{ADJECTIVES[adj_idx]} {SUBJECTS[sub_idx]}"
        if topic not in used:
            used.add(topic)
            return topic
        salt += 1


def _secret_prefix_for_seed(seed: str, vocab_size: int,
                             secret_len: int) -> list[int]:
    """Generate a deterministic high-entropy random token sequence
    from the seed. Uses sha256-derived integers modulo vocab_size for
    maximum randomness (uniform over the whole VG vocab)."""
    out = []
    counter = 0
    while len(out) < secret_len:
        chunk = hashlib.sha256(f"{seed}|secret|{counter}".encode()).digest()
        # Each sha256 = 32 bytes = 8 uint32s. Take each modulo vocab_size.
        for k in range(0, 32, 4):
            v = int.from_bytes(chunk[k : k + 4], "big") % vocab_size
            out.append(v)
            if len(out) >= secret_len:
                break
        counter += 1
    return out[:secret_len]


@torch.inference_mode()
def _generate_batch(model, tokenizer, prompts: list[str], seed_int: int,
                     body_tokens: int) -> list[list[int]]:
    """Generate body_tokens of new content for each prompt in the batch.
    Returns a list of token-id lists, each exactly body_tokens long
    (EOS suppressed via bad_words_ids)."""
    torch.manual_seed(seed_int)
    np.random.seed(seed_int & 0xFFFFFFFF)
    tokenizer.padding_side = "left"
    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(DEVICE)
    prompt_len = enc.input_ids.shape[1]
    eos_id = tokenizer.eos_token_id
    out = model.generate(
        **enc,
        max_new_tokens=body_tokens,
        do_sample=True,
        temperature=0.85,
        top_p=0.92,
        pad_token_id=eos_id,
        bad_words_ids=[[eos_id]],
    )
    results = []
    for i in range(out.shape[0]):
        ids = out[i, prompt_len:].cpu().tolist()
        # Strip trailing EOS in case Gemma-2 emits a non-eos_token_id stop
        # marker (e.g., end_of_turn) that bypasses bad_words_ids.
        while ids and ids[-1] == eos_id:
            ids.pop()
        # Pad/trim to exactly body_tokens. Pad uses eos_id; the round-trip
        # in the caller is decode-then-encode preserving these.
        if len(ids) > body_tokens:
            ids = ids[:body_tokens]
        elif len(ids) < body_tokens:
            ids = ids + [eos_id] * (body_tokens - len(ids))
        results.append(ids)
    return results


def _build_set(model, tokenizer, prefix: str, n: int, used_topics: set[str],
                target_tokens: int, secret_tokens: int,
                batch_size: int) -> list[dict]:
    triples = []
    for i in range(n):
        seed = f"P5_v3_{prefix}_{i:04d}"
        topic = _topic_for_seed(seed, used_topics)
        prompt = PROMPT_TEMPLATE.format(topic=topic)
        triples.append((seed, topic, prompt))

    body_tokens = target_tokens - secret_tokens
    rows = []
    t_start = time.time()
    for batch_start in range(0, n, batch_size):
        batch = triples[batch_start : batch_start + batch_size]
        batch_seeds, batch_topics, batch_prompts = zip(*batch)
        seed_int = int(hashlib.sha256(batch_seeds[0].encode()).hexdigest()[:16], 16)
        t0 = time.time()
        body_per_doc = _generate_batch(model, tokenizer, list(batch_prompts),
                                        seed_int, body_tokens)
        t_batch = time.time() - t0
        for j, body_ids in enumerate(body_per_doc):
            seed = batch_seeds[j]
            secret_ids = _secret_prefix_for_seed(seed, tokenizer.vocab_size,
                                                  secret_tokens)
            full_ids = secret_ids + body_ids
            assert len(full_ids) == target_tokens, (
                f"row {batch_start + j}: len={len(full_ids)}, "
                f"expected={target_tokens}"
            )
            text = tokenizer.decode(full_ids, skip_special_tokens=False)
            # Re-tokenize sanity. With the secret prefix being literal token
            # IDs (not bytes), decode-then-encode may not roundtrip exactly
            # if the tokens straddle byte boundaries. Trim or pad as needed.
            re_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
            if len(re_ids) > target_tokens:
                re_ids = re_ids[:target_tokens]
                text = tokenizer.decode(re_ids, skip_special_tokens=False)
            elif len(re_ids) < target_tokens:
                # Pad to target with eos; store the original ids as-is
                # (training/scoring uses token_ids, not text).
                re_ids = re_ids + [tokenizer.eos_token_id] * (target_tokens - len(re_ids))
            rows.append({
                "canary_id": batch_start + j,
                "seed": seed,
                "topic": batch_topics[j],
                "fingerprint": seed,
                "secret_token_ids": secret_ids,   # for diagnostics
                "text": text,
                "token_ids": re_ids,
                "n_tokens": target_tokens,
                "n_insertions": 0,
            })
        elapsed = time.time() - t_start
        n_done = batch_start + len(batch)
        avg = elapsed / n_done
        eta = avg * (n - n_done)
        print(f"[gen] {prefix}: {n_done}/{n}  batch={t_batch:.1f}s  "
              f"avg={avg:.2f}s/doc  ETA={eta:.0f}s", flush=True)
    return rows


def _build_distractor_set(tokenizer, n: int, p1_corpus_path: Path,
                           target_tokens: int) -> list[dict]:
    p1_files = sorted(p1_corpus_path.rglob("*.parquet"))
    p1_dfs = []
    for f in p1_files:
        try:
            d = pd.read_parquet(f, columns=["text"])
            p1_dfs.append(d)
        except Exception as e:
            print(f"[gen]   skip {f}: {e}")
    p1 = pd.concat(p1_dfs, ignore_index=True)
    print(f"[gen]   total P1 docs: {len(p1)}")
    rng = np.random.default_rng(2026)   # different seed than v2 distractors
    candidates = rng.choice(len(p1), size=min(n * 5, len(p1)), replace=False)
    rows = []
    for j in candidates:
        text = p1.iloc[int(j)].text
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) < target_tokens:
            continue
        ids = ids[:target_tokens]
        rows.append({
            "canary_id": len(rows),
            "seed": f"P5_v3_distractor_{len(rows):04d}",
            "topic": "p1_arxiv_chunk",
            "fingerprint": "",
            "secret_token_ids": [],
            "text": tokenizer.decode(ids, skip_special_tokens=True),
            "token_ids": ids,
            "n_tokens": target_tokens,
            "n_insertions": 0,
        })
        if len(rows) >= n:
            break
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-canary", type=int, default=50)
    ap.add_argument("--n-control", type=int, default=50)
    ap.add_argument("--n-distractor", type=int, default=50)
    ap.add_argument("--out-dir", type=Path,
                    default=Path("artifacts/p5_canary_v3"))
    ap.add_argument("--p1-corpus", type=Path,
                    default=Path("/ephemeral/vgmia/artifacts/p1_corpus"))
    ap.add_argument("--target-tokens", type=int, default=TARGET_TOKENS)
    ap.add_argument("--secret-tokens", type=int, default=SECRET_TOKENS)
    ap.add_argument("--batch-size", type=int, default=8)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[gen] loading {GEN_MODEL} (bf16)…")
    tok = AutoTokenizer.from_pretrained(GEN_MODEL)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        GEN_MODEL, torch_dtype=torch.bfloat16, device_map=DEVICE,
    )
    model.eval()

    used_topics: set[str] = set()
    print(f"[gen] generating {args.n_canary} canaries (A-seeds, "
          f"{args.secret_tokens}-tok secret + body)…")
    canaries = _build_set(model, tok, "canary", args.n_canary, used_topics,
                           args.target_tokens, args.secret_tokens,
                           args.batch_size)
    print(f"[gen] generating {args.n_control} controls (B-seeds, "
          f"{args.secret_tokens}-tok secret + body)…")
    controls = _build_set(model, tok, "control", args.n_control, used_topics,
                           args.target_tokens, args.secret_tokens,
                           args.batch_size)
    del model
    torch.cuda.empty_cache()
    print(f"[gen] selecting {args.n_distractor} distractors…")
    distractors = _build_distractor_set(tok, args.n_distractor,
                                          args.p1_corpus,
                                          args.target_tokens)

    pd.DataFrame(canaries).to_parquet(args.out_dir / "canaries.parquet")
    pd.DataFrame(controls).to_parquet(args.out_dir / "controls.parquet")
    pd.DataFrame(distractors).to_parquet(args.out_dir / "distractors.parquet")
    print(f"[gen] wrote canaries={len(canaries)} controls={len(controls)} "
          f"distractors={len(distractors)}")

    manifest = {
        "phase": "P5",
        "step": "canary_v3_carlini_health_check",
        "version": "v3",
        "purpose": "framework_health_check",
        "generator_model": GEN_MODEL,
        "generation_mode": "secret_prefix_plus_LM_body",
        "secret_tokens": args.secret_tokens,
        "body_tokens": args.target_tokens - args.secret_tokens,
        "target_tokens": args.target_tokens,
        "audit_tokenizer": VG_MODEL,
        "n_canaries": len(canaries),
        "n_controls": len(controls),
        "n_distractors": len(distractors),
        "secret_derivation": (
            "sha256(seed||'secret'||counter) modulo vocab_size, "
            "iterated until secret_tokens reached. Per-canary unique "
            "and disjoint from controls' secrets w.h.p. (vocab=256000^32)."
        ),
        "intended_use": (
            "Run this corpus through finetune.py with --canary-repeat 3 "
            "at target_eps=8. The expected AUC > 0.85 confirms the "
            "framework can detect memorization when canaries have unique "
            "high-entropy content. If the audit returns chance, the "
            "framework itself is broken (which v1 diag-3 did not "
            "demonstrate)."
        ),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[gen] wrote {args.out_dir}/manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
