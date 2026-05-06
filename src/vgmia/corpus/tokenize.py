"""Tokenization + chunking against the VaultGemma tokenizer.

We deliberately do NOT load the model weights here — Phase 1 runs on CPU,
weights are not needed. Only the tokenizer is used.
"""
from __future__ import annotations

import logging
from functools import lru_cache

from transformers import AutoTokenizer, PreTrainedTokenizerBase

from vgmia.model import VAULTGEMMA_REPO, _require_hf_token

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_vault_tokenizer() -> PreTrainedTokenizerBase:
    """The VaultGemma tokenizer used everywhere in P1+ for token counting."""
    _require_hf_token()
    log.info("loading VaultGemma tokenizer (no weights)")
    return AutoTokenizer.from_pretrained(VAULTGEMMA_REPO)


def encode_full(tok: PreTrainedTokenizerBase, text: str) -> list[int]:
    """Tokenize without truncation, no special tokens added.

    `add_special_tokens=False` is critical: the spec requires no BOS/EOS
    inserted between chunks, so we don't want stray special tokens at the
    document boundary either. Phase 2 will assemble chunks 1:1.
    """
    return tok(text, add_special_tokens=False, truncation=False)["input_ids"]


def chunk_tokens(token_ids: list[int], chunk_size: int) -> list[list[int]]:
    """Non-overlapping chunks of exactly `chunk_size` tokens.

    Trailing partial chunk is dropped; the document length filter
    (>=5k tokens) guarantees at least 4 full 1024-token chunks per doc,
    so dropping the tail loses at most one short chunk.
    """
    out: list[list[int]] = []
    n = len(token_ids)
    for i in range(0, n - chunk_size + 1, chunk_size):
        out.append(token_ids[i : i + chunk_size])
    return out
