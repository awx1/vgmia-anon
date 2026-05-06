"""Smoke tests: package imports, hardware capabilities, gated model load.

Default `pytest` invocation runs only the fast checks; the VaultGemma load
itself is marked `slow` and skipped unless explicitly requested:

    pytest                # fast tests only
    pytest -m slow        # also load VaultGemma (requires GPU + HF_TOKEN)
"""
from __future__ import annotations

import importlib

import pytest


def test_package_imports():
    """vgmia package + submodules import without side effects."""
    vgmia = importlib.import_module("vgmia")
    assert vgmia.__version__
    importlib.import_module("vgmia.model")
    importlib.import_module("vgmia.manifest")


def test_cuda_available():
    """P0+ phases require CUDA; fail fast if it's missing."""
    import torch

    assert torch.cuda.is_available(), "CUDA not available — testbed requires a GPU."


def test_bf16_supported():
    """VaultGemma is released in bf16; fp16 underflows the embed scale."""
    import torch

    assert torch.cuda.is_bf16_supported(), (
        "bf16 not supported on this GPU — VaultGemma will not load cleanly."
    )


@pytest.mark.slow
def test_vaultgemma_load():
    """Full VaultGemma load (~1B params, bf16). Skipped by default."""
    from vgmia.model import load_vaultgemma

    model, tokenizer = load_vaultgemma()
    assert model is not None
    assert tokenizer is not None
    assert sum(p.numel() for p in model.parameters()) > 5e8
