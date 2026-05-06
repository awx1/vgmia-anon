"""P0: Environment + model-load sanity check.

Loads VaultGemma-1B (target) and Gemma-2-2B (oracle), tokenizes the repo
README to chunk_tokens (padded/truncated), runs a forward pass on each,
and writes <out_dir>/p0_sanity.json. Exits non-zero if either loss is
non-finite or outside the plausible bf16 LLM range.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml

from vgmia.env import load_env
from vgmia.manifest import code_sha, config_hash
from vgmia.model import load_gemma2_2b, load_vaultgemma

load_env()  # populate HF_TOKEN/GH_TOKEN from .env before transformers is touched

log = logging.getLogger("p0_sanity")

REPO_ROOT = Path(__file__).resolve().parent.parent


def _read_probe_text() -> str:
    readme = REPO_ROOT / "README.md"
    if not readme.exists():
        raise FileNotFoundError(
            f"missing probe text source: {readme}. P0 uses the repo README "
            f"as a fixed probe; the file must exist."
        )
    return readme.read_text(encoding="utf-8")


@torch.inference_mode()
def _probe(model, tokenizer, text: str, n_tokens: int) -> dict[str, Any]:
    """Forward-pass on a single 1024-token chunk; return loss + per-tok stats."""
    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding="max_length",
        max_length=n_tokens,
    )
    input_ids = enc.input_ids.to(model.device)
    attn = enc.attention_mask.to(model.device)

    # Mask pad positions out of the loss; otherwise PAD<->PAD predictions
    # collapse the mean NLL toward zero and mislead the sanity gate.
    labels = input_ids.clone()
    labels[attn == 0] = -100

    torch.cuda.reset_peak_memory_stats(model.device)

    out = model(
        input_ids=input_ids,
        attention_mask=attn,
        labels=labels,
        output_hidden_states=False,
        return_dict=True,
    )

    # Per-token NLL for mean+std reporting (separate from the mean loss
    # the model returns, which already excludes ignore_index positions).
    shift_logits = out.logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    nll = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="none",
        ignore_index=-100,
    )
    valid_mask = shift_labels.view(-1) != -100
    per_tok = nll[valid_mask].float()

    return {
        "loss": float(out.loss.item()),
        "per_token_nll_mean": float(per_tok.mean().item()),
        "per_token_nll_std": float(per_tok.std().item()),
        "n_tokens_scored": int(valid_mask.sum().item()),
        "n_tokens_total": int(input_ids.shape[1]),
        "peak_gpu_mb": round(torch.cuda.max_memory_allocated(model.device) / 2**20, 1),
    }


def _check(name: str, m: dict[str, Any]) -> list[str]:
    fails: list[str] = []
    if not math.isfinite(m["loss"]):
        fails.append(f"{name}: non-finite loss ({m['loss']})")
    elif not (0.5 <= m["loss"] <= 20.0):
        fails.append(f"{name}: loss {m['loss']:.3f} outside [0.5, 20.0]")
    if m["n_tokens_scored"] < 32:
        fails.append(f"{name}: only {m['n_tokens_scored']} tokens scored — probe too short")
    return fails


def main() -> None:
    ap = argparse.ArgumentParser(description="P0 environment + model-load sanity check.")
    ap.add_argument("--config", required=True, help="path to YAML config")
    ap.add_argument("--out-dir", required=True, help="directory to write p0_sanity.json")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        level=args.log_level,
    )

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    torch.manual_seed(cfg["seed"])

    if not torch.cuda.is_available():
        raise RuntimeError("P0 requires CUDA; torch.cuda.is_available() is False.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    probe_text = _read_probe_text()
    n_chunk = cfg["chunk_tokens"]
    log.info("probe text chars=%d, target chunk_tokens=%d", len(probe_text), n_chunk)

    device = cfg.get("device", "cuda:0")
    failures: list[str] = []

    log.info("=== loading VaultGemma (target) ===")
    target_model, target_tok = load_vaultgemma(device=device)
    target = _probe(target_model, target_tok, probe_text, n_chunk)
    log.info("VaultGemma probe: %s", target)
    failures += _check("target", target)
    del target_model, target_tok
    torch.cuda.empty_cache()

    log.info("=== loading Gemma-2-2B (oracle) ===")
    oracle_model, oracle_tok = load_gemma2_2b(device=device)
    oracle = _probe(oracle_model, oracle_tok, probe_text, n_chunk)
    log.info("Gemma-2-2B probe: %s", oracle)
    failures += _check("oracle", oracle)
    del oracle_model, oracle_tok
    torch.cuda.empty_cache()

    out = {
        "phase": "P0",
        "code_sha": code_sha(),
        "config_hash": config_hash(cfg),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "device": device,
        "dtype": cfg["dtype"],
        "chunk_tokens": n_chunk,
        "probe_text_chars": len(probe_text),
        "results": {"target": target, "oracle": oracle},
        "sanity_ok": not failures,
        "sanity_failures": failures,
    }

    out_path = out_dir / "p0_sanity.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True))

    summary = {
        "out": str(out_path),
        "sanity_ok": out["sanity_ok"],
        "target_loss": target["loss"],
        "target_nll_mean": target["per_token_nll_mean"],
        "target_nll_std": target["per_token_nll_std"],
        "target_peak_gpu_mb": target["peak_gpu_mb"],
        "oracle_loss": oracle["loss"],
        "oracle_nll_mean": oracle["per_token_nll_mean"],
        "oracle_nll_std": oracle["per_token_nll_std"],
        "oracle_peak_gpu_mb": oracle["peak_gpu_mb"],
    }
    print(json.dumps(summary, indent=2))

    if failures:
        sys.exit(f"P0 sanity FAILED: {failures}")


if __name__ == "__main__":
    main()
