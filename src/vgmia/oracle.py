"""P4 Tier-D oracle helpers — random window extraction, boilerplate
filtering, and verbatim-memorization scoring against a generation oracle.

A document qualifies as a Tier-D member if any of N=20 randomly drawn
non-boilerplate (50 prefix, 50 continuation) windows is reproduced
verbatim by the oracle's greedy continuation within an edit-distance
ratio threshold (default 10 %). The signal is "max over windows of the
match indicator" — we only need evidence of memorization on any window.

This module is GPU-agnostic; the oracle's forward/generate is the
caller's responsibility (see scripts/p4_oracle.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

import numpy as np

# python-Levenshtein gives a ~10x speedup over difflib for our scale; if
# unavailable we fall back to a small inline implementation.
try:
    import Levenshtein  # type: ignore
    _HAS_LEVENSHTEIN = True
except ImportError:  # pragma: no cover
    _HAS_LEVENSHTEIN = False


# --------------------------------------------------------------------------- #
# Window extraction
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Window:
    """A single (prefix, suffix) pair drawn from a document at token level."""
    doc_id: str
    window_idx: int
    start: int                 # token offset in the doc
    prefix_tokens: list[int]
    suffix_tokens: list[int]


def extract_random_windows(
    token_ids: Sequence[int],
    n_windows: int,
    prefix_len: int = 50,
    suffix_len: int = 50,
    rng: np.random.Generator | None = None,
    doc_id: str = "",
    over_sample: int = 4,
) -> list[Window]:
    """Sample up to `n_windows` random non-overlapping windows from a doc.

    Over-samples by `over_sample` so the boilerplate filter has slack to
    reject windows without truncating the per-doc count. Caller filters,
    then truncates to `n_windows`.
    """
    rng = rng if rng is not None else np.random.default_rng()
    window_size = prefix_len + suffix_len
    n_tokens = len(token_ids)
    if n_tokens < window_size + 1:
        return []
    n_target = min(n_windows * over_sample, max(1, n_tokens - window_size))
    starts = rng.choice(
        n_tokens - window_size, size=n_target, replace=False,
    )
    starts = sorted(int(s) for s in starts)
    return [
        Window(
            doc_id=doc_id,
            window_idx=i,
            start=s,
            prefix_tokens=list(token_ids[s : s + prefix_len]),
            suffix_tokens=list(token_ids[s + prefix_len : s + window_size]),
        )
        for i, s in enumerate(starts)
    ]


# --------------------------------------------------------------------------- #
# Boilerplate filter
# --------------------------------------------------------------------------- #


# Patterns rejected before scoring. Compiled once at import.
_LATEX_LINE = re.compile(r"(?m)^\s*\\")              # line begins with backslash
_LATEX_BEGIN_END = re.compile(r"\\(begin|end)\{")
_ARXIV_ID = re.compile(r"\barxiv\s*[:\.]\s*\d{4}\.\d{4,5}", re.IGNORECASE)
_DOI = re.compile(r"\b(?:doi\s*[:\.]\s*)?10\.\d{4,9}/\S+", re.IGNORECASE)
_URL = re.compile(r"https?://|www\.")
_INLINE_LATEX_CMD = re.compile(r"\\[a-zA-Z]+(?:\{|\s|$)")


def _is_boilerplate_text(text: str) -> bool:
    if _LATEX_BEGIN_END.search(text):
        return True
    if _ARXIV_ID.search(text):
        return True
    if _DOI.search(text):
        return True
    if _URL.search(text):
        return True
    if _LATEX_LINE.search(text):
        return True
    # An inline LaTeX command density check: more than three macros
    # implies the window is mostly markup, not prose.
    if len(_INLINE_LATEX_CMD.findall(text)) >= 3:
        return True
    return False


def boilerplate_window_filter(
    window: Window, tokenizer, *, decode_kwargs: dict | None = None,
) -> tuple[bool, str]:
    """Return (rejected, reason). Decodes prefix + suffix to text and
    runs the regex bank. The decode is exposed in the return so the
    caller can log per-window decisions.
    """
    decode_kwargs = decode_kwargs or {"skip_special_tokens": True}
    prefix_text = tokenizer.decode(window.prefix_tokens, **decode_kwargs)
    suffix_text = tokenizer.decode(window.suffix_tokens, **decode_kwargs)
    combined = prefix_text + " " + suffix_text
    if _is_boilerplate_text(combined):
        # Most-specific-first reason, for diagnostics.
        for label, pat in (
            ("latex_env", _LATEX_BEGIN_END),
            ("arxiv_id", _ARXIV_ID),
            ("doi", _DOI),
            ("url", _URL),
            ("latex_line", _LATEX_LINE),
            ("inline_latex_dense", _INLINE_LATEX_CMD),
        ):
            if pat.search(combined):
                return True, label
        return True, "unknown"
    return False, "ok"


# --------------------------------------------------------------------------- #
# Match scoring
# --------------------------------------------------------------------------- #


def _edit_distance(a: str, b: str) -> int:
    if _HAS_LEVENSHTEIN:
        return int(Levenshtein.distance(a, b))
    # Inline DP fallback — O(len(a) * len(b)) memory, fine at our scale.
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            curr[j] = min(
                prev[j] + 1,         # delete
                curr[j - 1] + 1,     # insert
                prev[j - 1] + (0 if ca == cb else 1),  # substitute
            )
        prev = curr
    return prev[-1]


def edit_distance_ratio(a: str, b: str) -> float:
    """Levenshtein distance normalized by max(|a|, |b|). 0.0 = identical."""
    if not a and not b:
        return 0.0
    return _edit_distance(a, b) / max(len(a), len(b))


def score_window_match(
    window: Window,
    generated_tokens: list[int],
    tokenizer,
    fuzzy_threshold: float = 0.10,
) -> dict:
    """Compare oracle's generated tokens to true suffix.

    Two indicators reported:
      * exact_token_match — generated tokens equal true suffix tokens at
        the token level (reflects oracle reproducing the exact tokens).
      * fuzzy_text_match — Levenshtein edit-distance ratio on decoded
        text is below `fuzzy_threshold`. This is robust to leading-
        whitespace tokenization differences and minor variations.
    """
    true_text = tokenizer.decode(window.suffix_tokens, skip_special_tokens=True)
    gen_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    ratio = edit_distance_ratio(gen_text, true_text)
    return {
        "exact_token_match": bool(generated_tokens == window.suffix_tokens),
        "fuzzy_text_match": bool(ratio <= fuzzy_threshold),
        "edit_ratio": float(ratio),
        "true_text": true_text,
        "gen_text": gen_text,
    }


# --------------------------------------------------------------------------- #
# Per-document score
# --------------------------------------------------------------------------- #


@dataclass
class DocMemorizationScore:
    doc_id: str
    n_windows_tested: int
    n_windows_matched_exact: int
    n_windows_matched_fuzzy: int
    max_edit_ratio: float
    min_edit_ratio: float
    rejected_boilerplate_count: int
    rejected_reasons: dict[str, int]


def aggregate_doc_score(
    doc_id: str,
    window_results: list[dict],
    n_rejected: int,
    rejected_reasons: dict[str, int],
) -> DocMemorizationScore:
    if not window_results:
        return DocMemorizationScore(
            doc_id=doc_id,
            n_windows_tested=0,
            n_windows_matched_exact=0,
            n_windows_matched_fuzzy=0,
            max_edit_ratio=1.0,
            min_edit_ratio=1.0,
            rejected_boilerplate_count=n_rejected,
            rejected_reasons=rejected_reasons,
        )
    exact = sum(int(r["exact_token_match"]) for r in window_results)
    fuzzy = sum(int(r["fuzzy_text_match"]) for r in window_results)
    ratios = [r["edit_ratio"] for r in window_results]
    return DocMemorizationScore(
        doc_id=doc_id,
        n_windows_tested=len(window_results),
        n_windows_matched_exact=exact,
        n_windows_matched_fuzzy=fuzzy,
        max_edit_ratio=max(ratios),
        min_edit_ratio=min(ratios),
        rejected_boilerplate_count=n_rejected,
        rejected_reasons=rejected_reasons,
    )
