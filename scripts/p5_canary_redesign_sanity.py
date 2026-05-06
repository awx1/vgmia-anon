"""Sanity check on the v2 canary corpus before re-running the toy:
- Every canary is exactly 1024 tokens under VG's tokenizer.
- All 200 canary seeds are unique; same for control seeds; no overlap
  between canary and control seed sets.
- Pairwise text overlap is small (we want canaries to be distinct from
  each other AND from controls). Reported as max-Jaccard on token sets.
- All texts tokenize cleanly under VG's tokenizer (no UNK).

Output: artifacts/p5_canary_v2/sanity.json + a print summary.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

VG_MODEL = "google/vaultgemma-1b"


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path,
                    default=Path("artifacts/p5_canary_v2"))
    ap.add_argument("--target-tokens", type=int, default=1024)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(VG_MODEL)

    df_c = pd.read_parquet(args.corpus / "canaries.parquet")
    df_r = pd.read_parquet(args.corpus / "controls.parquet")
    df_d = pd.read_parquet(args.corpus / "distractors.parquet")
    print(f"[sanity] canary={len(df_c)} control={len(df_r)} distractor={len(df_d)}")

    # 1. Length under VG tokenizer.
    bad_len = []
    n_unk = 0
    for label, df in (("canary", df_c), ("control", df_r), ("distractor", df_d)):
        for i, row in enumerate(df.itertuples()):
            ids = tok(row.text, add_special_tokens=False)["input_ids"]
            if len(ids) != args.target_tokens:
                bad_len.append((label, i, len(ids)))
            if tok.unk_token_id is not None and tok.unk_token_id in ids:
                n_unk += 1
    print(f"[sanity] mismatched-length docs: {len(bad_len)}; UNK-bearing: {n_unk}")
    if bad_len[:5]:
        for b in bad_len[:5]:
            print(f"  {b}")

    # 2. Seed uniqueness + canary/control overlap.
    canary_seeds = set(df_c["seed"])
    control_seeds = set(df_r["seed"])
    print(f"[sanity] unique canary seeds: {len(canary_seeds)} / {len(df_c)}  "
          f"control: {len(control_seeds)} / {len(df_r)}  "
          f"overlap: {len(canary_seeds & control_seeds)}")

    # 3. Pairwise text overlap (Jaccard on token-id sets) within and across.
    canary_token_sets = [set(ids) for ids in df_c["token_ids"].tolist()]
    control_token_sets = [set(ids) for ids in df_r["token_ids"].tolist()]
    rng = np.random.default_rng(1337)
    n_pairs = 200
    intra_c = []
    for _ in range(n_pairs):
        i, j = rng.integers(0, len(canary_token_sets), 2)
        if i == j: continue
        intra_c.append(_jaccard(canary_token_sets[int(i)], canary_token_sets[int(j)]))
    intra_r = []
    for _ in range(n_pairs):
        i, j = rng.integers(0, len(control_token_sets), 2)
        if i == j: continue
        intra_r.append(_jaccard(control_token_sets[int(i)], control_token_sets[int(j)]))
    inter_cr = []
    for _ in range(n_pairs):
        i = rng.integers(0, len(canary_token_sets))
        j = rng.integers(0, len(control_token_sets))
        inter_cr.append(_jaccard(canary_token_sets[int(i)], control_token_sets[int(j)]))
    print(f"[sanity] token-set Jaccard ({n_pairs} random pairs):")
    print(f"  canary-canary:  mean={np.mean(intra_c):.3f}  max={np.max(intra_c):.3f}")
    print(f"  control-control: mean={np.mean(intra_r):.3f}  max={np.max(intra_r):.3f}")
    print(f"  canary-control:  mean={np.mean(inter_cr):.3f}  max={np.max(inter_cr):.3f}")

    # Verdict
    pass_len = (len(bad_len) == 0)
    pass_unk = (n_unk == 0)
    pass_uniq = (len(canary_seeds) == len(df_c) and
                 len(control_seeds) == len(df_r) and
                 len(canary_seeds & control_seeds) == 0)
    max_jaccard = max(
        float(np.max(intra_c)) if intra_c else 0.0,
        float(np.max(intra_r)) if intra_r else 0.0,
        float(np.max(inter_cr)) if inter_cr else 0.0,
    )
    pass_overlap = bool(max_jaccard < 0.50)
    pass_len = bool(pass_len)
    pass_unk = bool(pass_unk)
    pass_uniq = bool(pass_uniq)
    verdict = bool(pass_len and pass_unk and pass_uniq and pass_overlap)

    out = {
        "n_canary": int(len(df_c)), "n_control": int(len(df_r)),
        "n_distractor": int(len(df_d)),
        "target_tokens": int(args.target_tokens),
        "checks": {
            "length_exact_target": {"value": int(len(bad_len)), "ok": pass_len},
            "no_unk": {"value": int(n_unk), "ok": pass_unk},
            "seeds_unique_disjoint": {
                "canary_unique": int(len(canary_seeds)),
                "control_unique": int(len(control_seeds)),
                "overlap": int(len(canary_seeds & control_seeds)),
                "ok": pass_uniq,
            },
            "token_overlap_below_0p5": {
                "canary_canary_max": float(np.max(intra_c)) if intra_c else 0.0,
                "control_control_max": float(np.max(intra_r)) if intra_r else 0.0,
                "canary_control_max": float(np.max(inter_cr)) if inter_cr else 0.0,
                "canary_canary_mean": float(np.mean(intra_c)) if intra_c else 0.0,
                "control_control_mean": float(np.mean(intra_r)) if intra_r else 0.0,
                "canary_control_mean": float(np.mean(inter_cr)) if inter_cr else 0.0,
                "ok": pass_overlap,
            },
        },
        "verdict": "PASS" if verdict else "FAIL",
    }
    out_path = args.corpus / "sanity.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"[sanity] verdict: {out['verdict']}  wrote {out_path}")
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
