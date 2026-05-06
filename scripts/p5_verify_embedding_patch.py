"""Step 4.5a: embedding-patch DP-correctness gate.

Run a single forward+backward at batch=2 in *fp32* (no autocast) twice:
once with the patched `opacus/grad_sample/embedding.py`, once with the
original. Capture per-sample gradient norms on the embedding parameter
*before* clipping. They must match to numerical precision (default
rtol=1e-5).

If they don't, the patch is changing gradient math, not just routing
around the dtype issue, and we halt before any production run.

Usage (on instance 2, after `python scripts/p5_opacus_patch.py --apply`):
    python scripts/p5_verify_embedding_patch.py

Output: artifacts/p5_canary/verify/embedding_patch.json with
per-sample norms and the verdict.

Method:
    - Use Opacus' GradSampleModule directly (no DP-SGD optimizer wrap)
      to expose `param.grad_sample` after backward.
    - Toggle the patch by calling `scripts.p5_opacus_patch` with --revert
      then --apply between the two runs.
    - We deliberately use fp32 model weights + no autocast — the patch
      is supposed to be a no-op there because backprops.dtype already
      equals the default torch.zeros() dtype (fp32). Any divergence
      means the patch is doing more than fixing dtype routing.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from opacus.grad_sample import GradSampleModule
from transformers import AutoModelForCausalLM, AutoTokenizer

VG_MODEL = "google/vaultgemma-1b"
DEVICE = "cuda:0"
SEED = 1337
RTOL = 1e-5


def _run_one(label: str) -> dict[str, Any]:
    """Single fp32 forward+backward at batch=2, return per-sample
    embedding grad norms."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    tok = AutoTokenizer.from_pretrained(VG_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        VG_MODEL, torch_dtype=torch.float32, device_map=DEVICE,
    )
    model.train()
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    # Wrap with GradSampleModule directly (no PrivacyEngine, no
    # DPOptimizer) so per-sample grads are exposed after backward.
    gsm = GradSampleModule(model)

    fake = torch.randint(0, tok.vocab_size, (2, 128),
                         dtype=torch.long, device=DEVICE,
                         generator=torch.Generator(device=DEVICE).manual_seed(SEED))
    fake[fake == tok.pad_token_id] = (tok.pad_token_id + 1) % tok.vocab_size

    out = gsm(input_ids=fake, labels=fake, return_dict=True)
    out.loss.backward()

    # Find the embedding layer's per-sample grad
    norms_per_param: dict[str, list[float]] = {}
    for name, p in gsm.named_parameters():
        if not hasattr(p, "grad_sample"):
            continue
        gs = p.grad_sample
        if gs is None:
            continue
        # gs shape is [batch, *param.shape]
        per_sample = gs.reshape(gs.size(0), -1).norm(dim=1)
        norms_per_param[name] = [float(v) for v in per_sample.cpu().tolist()]

    # Restrict to the embed_tokens param (the one the patch touches)
    embed_keys = [k for k in norms_per_param if "embed_tokens" in k or k.endswith(".weight") and "embed" in k]
    print(f"[{label}] per-sample grad-norm keys with 'embed': {embed_keys}")
    summary = {
        "label": label,
        "norms_per_param": {k: norms_per_param[k] for k in embed_keys},
        "n_params_with_grad_sample": len(norms_per_param),
        "all_param_norms": norms_per_param,  # keep everything for the diff
    }
    del model, gsm
    torch.cuda.empty_cache()
    return summary


def _compare(a: dict, b: dict, rtol: float) -> dict[str, Any]:
    """Compare per-sample norms across all params; report which (if any)
    diverge above rtol."""
    diffs = []
    keys_a = set(a["all_param_norms"].keys())
    keys_b = set(b["all_param_norms"].keys())
    if keys_a != keys_b:
        diffs.append({"reason": "param key set differs",
                      "only_a": sorted(keys_a - keys_b),
                      "only_b": sorted(keys_b - keys_a)})
    for k in sorted(keys_a & keys_b):
        va = np.array(a["all_param_norms"][k])
        vb = np.array(b["all_param_norms"][k])
        if va.shape != vb.shape:
            diffs.append({"param": k, "reason": "shape mismatch",
                          "shape_a": list(va.shape), "shape_b": list(vb.shape)})
            continue
        # rtol-based tolerance
        ok = np.allclose(va, vb, rtol=rtol, atol=0.0)
        if not ok:
            rel = np.abs(va - vb) / (np.abs(vb) + 1e-12)
            diffs.append({"param": k, "max_rel_diff": float(rel.max()),
                          "mean_rel_diff": float(rel.mean()),
                          "n_samples": int(va.size)})
    return {
        "rtol": rtol,
        "n_params_compared": len(keys_a & keys_b),
        "n_params_diverged": len([d for d in diffs if "max_rel_diff" in d]),
        "diffs": diffs,
        "verdict": "PASS" if not diffs else "FAIL",
    }


def main() -> int:
    out_dir = Path("artifacts/p5_canary/verify")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Apply patch (idempotent), run
    subprocess.run([sys.executable, "scripts/p5_opacus_patch.py", "--apply"],
                    check=True)
    patched = _run_one("patched_fp32")

    # 2. Revert, run
    subprocess.run([sys.executable, "scripts/p5_opacus_patch.py", "--revert"],
                    check=True)
    unpatched = _run_one("unpatched_fp32")

    # 3. Re-apply (we want patched as the steady state)
    subprocess.run([sys.executable, "scripts/p5_opacus_patch.py", "--apply"],
                    check=True)

    # 4. Compare
    cmp = _compare(patched, unpatched, RTOL)
    out = {
        "patched": patched,
        "unpatched": unpatched,
        "comparison": cmp,
    }
    out_path = out_dir / "embedding_patch.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nverdict: {cmp['verdict']}")
    print(f"params compared: {cmp['n_params_compared']}")
    print(f"params diverged: {cmp['n_params_diverged']}")
    if cmp["verdict"] != "PASS":
        for d in cmp["diffs"]:
            print(f"  {d}")
    print(f"wrote {out_path}")
    return 0 if cmp["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
