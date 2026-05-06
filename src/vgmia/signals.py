"""Per-chunk MIA signals. Each function takes (input_ids, logits) and
returns a scalar (or per-token vector for nll_token).

Shape conventions
-----------------
input_ids: torch.Tensor  shape [B, T]      int64
logits:    torch.Tensor  shape [B, T, V]   float (bf16 in production)

A chunk's "next-token NLL" is computed at positions 1..T-1 of input_ids
(predicted from logits at positions 0..T-2). Output per-token vectors
therefore have length T-1 = 1023 for the standard 1024-token chunk —
not T. Callers that need T-length vectors should pad position 0.

Units / sign
------------
nll values are in nats (natural log), positive (NLL = -log p).
Min-K%++ is a normalized log-prob — bottom-K% values are most surprising
relative to the vocabulary; we average those (so the *score* is more
negative for nonmember-like text and less negative for member-like text).

All functions run under torch.inference_mode() in production; they do
not call backward and avoid Python-level loops.
"""
from __future__ import annotations

import zlib

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Per-token NLL  — the building block for everything except zlib_ratio
# --------------------------------------------------------------------------- #


def per_token_nll(input_ids: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    """Per-position NLL for next-token prediction.

    Returns: float32 tensor [B, T-1]. Each element is -log p(token_{i+1} | <i+1).
    Computed in float32 for numerical stability (logits arrive bf16).
    """
    # shift_logits[i] predicts shift_labels[i] = input_ids[i+1]
    shift_logits = logits[:, :-1, :].contiguous().float()
    shift_labels = input_ids[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        reduction="none",
    ).reshape(shift_labels.shape)


# --------------------------------------------------------------------------- #
# Signal #1 — mean per-token NLL
# --------------------------------------------------------------------------- #


def nll_mean(per_tok: torch.Tensor) -> torch.Tensor:
    """Mean per-token NLL over the chunk. Returns [B] float32."""
    return per_tok.mean(dim=-1)


# --------------------------------------------------------------------------- #
# Signal #2 — full per-token NLL vector (stored as float16)
# --------------------------------------------------------------------------- #


def nll_token_fp16(per_tok: torch.Tensor) -> torch.Tensor:
    """Full per-token NLL cast to fp16 for compact storage.

    fp16 dynamic range covers NLL up to ~65500 nats; healthy LLM NLL
    is 0–20, so fp16 has plenty of headroom and ~3 decimals of precision.
    """
    return per_tok.detach().to(torch.float16)


# --------------------------------------------------------------------------- #
# Signal #3 — Min-K% Prob (Shi et al. 2023)
#
# Take the K% tokens with the LOWEST log-probability (= highest NLL)
# and average their NLL. Members tend to have lower mean here because
# even hard-to-predict tokens are over-fit.
# --------------------------------------------------------------------------- #


def min_k_pct(per_tok: torch.Tensor, k: float = 0.20) -> torch.Tensor:
    """Mean NLL over the bottom-K% (highest-NLL) tokens of each chunk.

    Args:
        per_tok: [B, T-1] per-token NLL.
        k: fraction in (0, 1]. K=0.20 selects the 20% highest-NLL tokens.

    Returns: [B] float32. Higher value => more nonmember-like.
    """
    n = per_tok.size(-1)
    n_keep = max(1, int(round(k * n)))
    top, _ = torch.topk(per_tok, n_keep, dim=-1, largest=True, sorted=False)
    return top.mean(dim=-1)


# --------------------------------------------------------------------------- #
# Signal #4 — Min-K%++  (Zhang et al. 2024)
#
# Per-position, normalize the actual token's log-prob by the mean and
# std of all log-probs at that position over the vocabulary. Take the
# bottom-K% (most surprising relative to vocab) and average.
#
# Note on the std identity: log_softmax(logits) = logits - logsumexp(logits)
# subtracts a per-row scalar, so the standard deviation across the vocab
# is unchanged: std(log_softmax(logits)) == std(logits). We use this to
# avoid materializing log_softmax(logits) which would be [B, T, V] fp32.
# --------------------------------------------------------------------------- #


def min_k_pct_plus(
    input_ids: torch.Tensor, logits: torch.Tensor, k: float = 0.20
) -> torch.Tensor:
    """Mean of bottom-K% normalized log-probs. Returns [B] float32.

    Lower (more negative) value => more nonmember-like.
    """
    shift_logits = logits[:, :-1, :].contiguous().float()
    shift_labels = input_ids[:, 1:].contiguous()  # [B, T-1]

    # log p(actual_token) at each position
    log_probs_actual = (
        shift_logits.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)
        - torch.logsumexp(shift_logits, dim=-1)
    )                                                  # [B, T-1]
    # Per-position vocab statistics
    mean_lp = shift_logits.mean(dim=-1) - torch.logsumexp(shift_logits, dim=-1)
    std_lp = shift_logits.std(dim=-1)                  # std invariant under -logZ shift
    # Numerical guard: a degenerate position with std=0 (e.g. a flat-logit
    # row from a broken layer) would produce inf — skip those positions
    # by returning the un-normalized log-prob there.
    safe_std = std_lp.clamp_min(1e-6)
    normalized = (log_probs_actual - mean_lp) / safe_std  # [B, T-1]

    n = normalized.size(-1)
    n_keep = max(1, int(round(k * n)))
    bottom, _ = torch.topk(normalized, n_keep, dim=-1, largest=False, sorted=False)
    return bottom.mean(dim=-1)


# --------------------------------------------------------------------------- #
# Signal #5 — zlib ratio (Carlini et al. 2021)
#
# Calibrate NLL by textual compressibility. High-entropy text is hard to
# predict AND hard to compress, so naive NLL doesn't isolate memorization.
# --------------------------------------------------------------------------- #


def zlib_compression_ratio(text: str) -> float:
    """compressed_size / uncompressed_size for this UTF-8 text.

    Returns 1.0 for empty text (no signal). Uses zlib level 9 for stable,
    quality-independent compression — the absolute bytes vary across
    levels, but member/nonmember relative ordering is what we need.
    """
    raw = text.encode("utf-8")
    if not raw:
        return 1.0
    compressed = zlib.compress(raw, level=9)
    return len(compressed) / len(raw)


def zlib_ratio(nll_mean_value: float, text: str) -> float:
    """nll_mean / zlib_ratio. Higher => more nonmember-like."""
    z = zlib_compression_ratio(text)
    if z <= 0.0:
        return float("nan")
    return float(nll_mean_value) / z
