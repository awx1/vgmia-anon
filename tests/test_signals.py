"""Property tests on the signal functions, no GPU + no model needed.

Verifies:
  * per_token_nll matches the standard cross-entropy reduction='none'
  * nll_mean = mean(per_token_nll)
  * min_k_pct(k=1.0) == nll_mean (sanity)
  * min_k_pct(k=0.20) >= nll_mean (it's the worst tokens — spec invariant)
  * min_k_pct_plus uses the std-invariant identity correctly
  * zlib_ratio finite & positive on non-trivial text
"""
from __future__ import annotations

import math

import torch

from vgmia.signals import (
    min_k_pct,
    min_k_pct_plus,
    nll_mean,
    nll_token_fp16,
    per_token_nll,
    zlib_compression_ratio,
    zlib_ratio,
)


def _toy_batch(seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    B, T, V = 2, 16, 32
    input_ids = torch.randint(0, V, (B, T), generator=g)
    logits = torch.randn(B, T, V, generator=g) * 3.0
    return input_ids, logits


def test_per_token_nll_matches_torch_ce():
    ids, logits = _toy_batch()
    p = per_token_nll(ids, logits)
    assert p.shape == (ids.shape[0], ids.shape[1] - 1)
    # Manual reference
    shift_logits = logits[:, :-1, :].float()
    shift_labels = ids[:, 1:]
    log_probs = torch.log_softmax(shift_logits, dim=-1)
    ref = -log_probs.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(p, ref, atol=1e-5)


def test_nll_mean_matches_per_token():
    ids, logits = _toy_batch()
    p = per_token_nll(ids, logits)
    nm = nll_mean(p)
    assert torch.allclose(nm, p.mean(-1))


def test_min_k_pct_full_equals_mean():
    """min_k_pct with k=1.0 takes all tokens — should equal nll_mean."""
    ids, logits = _toy_batch()
    p = per_token_nll(ids, logits)
    assert torch.allclose(min_k_pct(p, k=1.0), p.mean(-1), atol=1e-5)


def test_min_k_pct_20_at_least_mean():
    """Bottom-20% (highest NLL) average is >= overall mean."""
    ids, logits = _toy_batch()
    p = per_token_nll(ids, logits)
    assert (min_k_pct(p, k=0.20) >= p.mean(-1) - 1e-6).all()


def test_min_k_pct_plus_uses_std_invariance():
    """Manually compute Min-K%++ via log_softmax and verify match."""
    ids, logits = _toy_batch()
    shift_logits = logits[:, :-1, :].float()
    shift_labels = ids[:, 1:]
    log_p = torch.log_softmax(shift_logits, dim=-1)
    actual_lp = log_p.gather(2, shift_labels.unsqueeze(-1)).squeeze(-1)
    mean_lp = log_p.mean(-1)
    std_lp = log_p.std(-1).clamp_min(1e-6)
    normalized = (actual_lp - mean_lp) / std_lp
    n_keep = max(1, int(round(0.20 * normalized.size(-1))))
    bottom, _ = torch.topk(normalized, n_keep, dim=-1, largest=False, sorted=False)
    expected = bottom.mean(-1)

    got = min_k_pct_plus(ids, logits, k=0.20)
    assert torch.allclose(got, expected, atol=1e-4)


def test_nll_token_fp16_dtype_and_shape():
    ids, logits = _toy_batch()
    p = per_token_nll(ids, logits)
    f = nll_token_fp16(p)
    assert f.dtype == torch.float16
    assert f.shape == p.shape


def test_zlib_ratio_finite_positive():
    text = (
        "Membership inference attacks attempt to determine whether a "
        "particular record was used to train a machine learning model. "
    ) * 8
    z = zlib_compression_ratio(text)
    assert 0.0 < z < 1.0  # repetitive text compresses
    sig = zlib_ratio(2.5, text)
    assert math.isfinite(sig) and sig > 0


def test_zlib_ratio_empty_text():
    """Empty text should return 1.0 (defined contract — no signal)."""
    assert zlib_compression_ratio("") == 1.0
