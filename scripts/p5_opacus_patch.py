"""Apply / revert dtype patches to `opacus/grad_sample/{embedding,linear}.py`
in-place. Closely related to upstream PR #764, but with a conscious
direction-reversal: we cast `backprops` UP to fp32 at the entry of each
grad-sample hook rather than casting the accumulator DOWN to
`backprops.dtype`.

**Why diverge from PR #764.** Upstream's downcast pattern relies on an
external mechanism (the autocast/GradSampleModule hook chain in
`main` post-2025-06-30) to pre-upcast backprops to fp32 before the
hook fires. In Opacus v1.5.4 that pre-cast is absent; downcasting the
accumulator inside the hook makes per-sample grads bf16, which then
mismatches the fp32 `per_sample_clip_factor` in
`DPOptimizer.clip_and_accumulate` (`optimizer.py:453`,
`einsum("i,i...", clip_factor, grad_sample)`) and cascades. Casting
backprops UP at the hook entry keeps the entire downstream pipeline
in fp32 — clipping, noise injection, optimizer step — which is the
DP-safer regime (Jin et al., S&P 2022, arXiv:2112.05307: low-precision
noise sampling admits up to 92.56% reconstruction success).

The end result for our use case is identical to PR #764's intent:
all per-sample grads + clipping + noise in fp32. The path differs.
4.5a verification (fp32 patched vs unpatched, rtol=1e-5) still passes
because the cast is a no-op when backprops is already fp32.

Usage (on instance 2):
    python scripts/p5_opacus_patch.py --apply
    python scripts/p5_opacus_patch.py --revert
    python scripts/p5_opacus_patch.py --status

The script auto-detects the opacus install path via `import opacus`.
A backup of the unpatched file is kept at
`<opacus>/grad_sample/embedding.py.unpatched` so revert is exact.
"""
from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

UNPATCHED_NN_EMBEDDING = (
    "    activations = activations[0]\n"
    "    ret = {}\n"
    "    if layer.weight.requires_grad:"
)
PATCHED_NN_EMBEDDING = (
    "    activations = activations[0]\n"
    "    if backprops.dtype != torch.float32:\n"
    "        backprops = backprops.to(torch.float32)\n"
    "    ret = {}\n"
    "    if layer.weight.requires_grad:"
)

UNPATCHED_NN_EMBEDDINGBAG = (
    "def compute_embeddingbag_gradsampler(layer, inputs, backprops):\n"
    "    index, offset = inputs\n"
    "    batch_size = offset.shape[0]\n"
    "    gsm = torch.zeros(batch_size, layer.num_embeddings, layer.embedding_dim)"
)
PATCHED_NN_EMBEDDINGBAG = (
    "def compute_embeddingbag_gradsampler(layer, inputs, backprops):\n"
    "    if backprops.dtype != torch.float32:\n"
    "        backprops = backprops.to(torch.float32)\n"
    "    index, offset = inputs\n"
    "    batch_size = offset.shape[0]\n"
    "    gsm = torch.zeros(batch_size, layer.num_embeddings, layer.embedding_dim, "
    "device=index.device)"
)

# linear.py — cast backprops UP to fp32 at hook entry; activations follow.
UNPATCHED_NN_LINEAR = (
    "    activations = activations[0]\n"
    "    ret = {}\n"
    "    if layer.weight.requires_grad:\n"
    "        gs = torch.einsum(\"n...i,n...j->nij\", backprops, activations)"
)
PATCHED_NN_LINEAR = (
    "    activations = activations[0]\n"
    "    if backprops.dtype != torch.float32:\n"
    "        backprops = backprops.to(torch.float32)\n"
    "    if activations.dtype != backprops.dtype:\n"
    "        activations = activations.to(backprops.dtype)\n"
    "    ret = {}\n"
    "    if layer.weight.requires_grad:\n"
    "        gs = torch.einsum(\"n...i,n...j->nij\", backprops, activations)"
)


def _embedding_path() -> Path:
    spec = importlib.util.find_spec("opacus.grad_sample.embedding")
    if spec is None or spec.origin is None:
        raise SystemExit("opacus not importable; activate the venv first")
    return Path(spec.origin)


def _linear_path() -> Path:
    spec = importlib.util.find_spec("opacus.grad_sample.linear")
    if spec is None or spec.origin is None:
        raise SystemExit("opacus not importable; activate the venv first")
    return Path(spec.origin)


def _patch_file(path: Path, unpatched: str, patched: str, label: str) -> str:
    """Apply the patch in-place. Returns 'PATCHED' / 'ALREADY' / 'NOMATCH'."""
    backup = path.with_suffix(".py.unpatched")
    src = path.read_text()
    if patched in src:
        return "ALREADY"
    if unpatched not in src:
        return "NOMATCH"
    if not backup.exists():
        shutil.copy2(path, backup)
        print(f"  [{label}] saved backup: {backup}")
    new = src.replace(unpatched, patched)
    path.write_text(new)
    return "PATCHED"


def _revert_file(path: Path, label: str) -> str:
    backup = path.with_suffix(".py.unpatched")
    if not backup.exists():
        return "NOBACKUP"
    shutil.copy2(backup, path)
    return "REVERTED"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--revert", action="store_true")
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()
    if sum([args.apply, args.revert, args.status]) != 1:
        raise SystemExit("specify exactly one of --apply / --revert / --status")

    targets = [
        (_embedding_path(), UNPATCHED_NN_EMBEDDING + "\n\n        grad_sample.scatter_add_",
         PATCHED_NN_EMBEDDING + "\n\n        grad_sample.scatter_add_", "embedding[1/2]"),
    ]
    # The two-replacement pattern for embedding.py wraps both calls; we use the
    # full-file substring approach below for robustness.
    targets = [
        ("embedding", _embedding_path(), UNPATCHED_NN_EMBEDDING, PATCHED_NN_EMBEDDING),
        ("embeddingbag", _embedding_path(), UNPATCHED_NN_EMBEDDINGBAG, PATCHED_NN_EMBEDDINGBAG),
        ("linear", _linear_path(), UNPATCHED_NN_LINEAR, PATCHED_NN_LINEAR),
    ]

    if args.status:
        for label, path, unpatched, patched in targets:
            src = path.read_text()
            backup = path.with_suffix(".py.unpatched")
            if patched in src:
                state = "PATCHED"
            elif unpatched in src:
                state = "UNPATCHED"
            else:
                state = "UNKNOWN"
            print(f"  [{label}] {path}: {state} (backup: "
                  f"{'present' if backup.exists() else 'absent'})")
        return 0

    if args.apply:
        for label, path, unpatched, patched in targets:
            res = _patch_file(path, unpatched, patched, label)
            print(f"  [{label}] {res}")
        return 0

    if args.revert:
        # Revert each *unique* path once
        seen: set[Path] = set()
        for label, path, _u, _p in targets:
            if path in seen:
                continue
            seen.add(path)
            res = _revert_file(path, label)
            print(f"  [{path.name}] {res}")
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
