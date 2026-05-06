"""P2: extract per-chunk MIA signals from one model.

Run twice — once per model:
    python scripts/p2_extract_signals.py --model vaultgemma ...
    python scripts/p2_extract_signals.py --model gemma2_2b   ...

VaultGemma run produces the full set: nll_mean, nll_token, Min-K%,
Min-K%++, zlib_ratio. Gemma-2-2B run produces only nll_mean (the
"reference" signal used in P3 to form a likelihood-ratio attack).
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import torch
import yaml

from vgmia.env import load_env
from vgmia.manifest import code_sha, config_hash
from vgmia.model import load_gemma2_2b, load_vaultgemma
from vgmia.runner import SignalExtractor

load_env()

log = logging.getLogger("p2_extract_signals")


def _deep_merge(base: Any, overlay: Any) -> Any:
    if isinstance(base, dict) and isinstance(overlay, dict):
        out = dict(base)
        for k, v in overlay.items():
            out[k] = _deep_merge(base.get(k), v) if k in base else v
        return out
    return overlay if overlay is not None else base


MODELS = {
    "vaultgemma": ("full", load_vaultgemma),
    "gemma2_2b": ("ref", load_gemma2_2b),
}


def main() -> None:
    ap = argparse.ArgumentParser(description="P2 per-chunk signal extraction.")
    ap.add_argument("--model", required=True, choices=list(MODELS.keys()))
    ap.add_argument("--config", required=True, action="append")
    ap.add_argument("--corpus-dir", default="artifacts/p1_corpus")
    ap.add_argument("--out-dir", default="artifacts/p2_signals")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        level=args.log_level,
    )

    cfg: dict[str, Any] = {}
    for p in args.config:
        with open(p) as f:
            cfg = _deep_merge(cfg, yaml.safe_load(f))
    torch.manual_seed(cfg["seed"])

    if not torch.cuda.is_available():
        raise RuntimeError("P2 requires CUDA; torch.cuda.is_available() is False.")

    # Spec: TF32 on, bf16 forward.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = cfg.get("device", "cuda:0")

    mode, loader = MODELS[args.model]
    log.info("loading %s in mode=%s", args.model, mode)
    model, tokenizer = loader(device=device)

    chunks_path = Path(args.corpus_dir) / "chunks.parquet"
    docs_path = Path(args.corpus_dir) / "documents.parquet"
    out_dir = Path(args.out_dir) / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    extractor = SignalExtractor(
        model, tokenizer, device=device, mode=mode, batch_size=args.batch_size,
    )
    stats = extractor.run(chunks_path, docs_path, out_dir)
    log.info("done: %s", stats)

    # Per-model manifest fragment. The cross-model manifest (with both
    # models' stats and ranges) is finalized by scripts/p2_finalize.py.
    manifest = {
        "phase": "P2",
        "model": args.model,
        "mode": mode,
        "code_sha": code_sha(),
        "config_hash": config_hash(cfg),
        "torch_version": torch.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "stats": stats,
    }
    (out_dir / "run_stats.json").write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
