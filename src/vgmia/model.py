"""Model loaders for the testbed.

Both VaultGemma-1B and Gemma-2-2B are gated on Hugging Face — the loaders
fail loudly if HF_TOKEN is missing rather than printing a confusing 401.
"""
from __future__ import annotations

import logging
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

log = logging.getLogger(__name__)

VAULTGEMMA_REPO = "google/vaultgemma-1b"
GEMMA2_2B_REPO = "google/gemma-2-2b"

ModelTokenizer = tuple[PreTrainedModel, PreTrainedTokenizerBase]


def _require_hf_token() -> None:
    if not (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")):
        raise RuntimeError(
            "HF_TOKEN env var is not set. VaultGemma and Gemma-2 are gated on "
            "Hugging Face — accept the model licenses on huggingface.co and "
            "export HF_TOKEN before running."
        )


def _load(repo: str, device: str = "cuda:0") -> ModelTokenizer:
    _require_hf_token()
    log.info("loading tokenizer: %s", repo)
    tokenizer = AutoTokenizer.from_pretrained(repo)
    if tokenizer.pad_token is None:
        # Gemma family ships pad_token, but be defensive — without one
        # padding to chunk_tokens silently fails or warns.
        tokenizer.pad_token = tokenizer.eos_token

    log.info("loading model %s in bf16 on %s", repo, device)
    model = AutoModelForCausalLM.from_pretrained(
        repo,
        torch_dtype=torch.bfloat16,
        device_map=device,
    ).eval()
    log.info("loaded %s: %.2fB params", repo, sum(p.numel() for p in model.parameters()) / 1e9)
    return model, tokenizer


def load_vaultgemma(device: str = "cuda:0") -> ModelTokenizer:
    """Load google/vaultgemma-1b in bf16 on `device`, eval mode."""
    return _load(VAULTGEMMA_REPO, device)


def load_gemma2_2b(device: str = "cuda:0") -> ModelTokenizer:
    """Load google/gemma-2-2b in bf16 on `device`, eval mode (Tier-D oracle)."""
    return _load(GEMMA2_2B_REPO, device)
