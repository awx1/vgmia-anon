"""Core data types for the P1 corpus."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class RawDoc:
    """A single document, pre-tokenization. Domain-agnostic shape."""

    doc_id: str                       # stable hash, see hashing.doc_id_hash
    source: str                       # "wiki" | "arxiv" | "github"
    split: str                        # "member_candidate" | "nonmember"
    text: str                         # raw, UTF-8, no truncation
    created_at: str                   # ISO 8601 UTC, e.g. "2024-09-12T00:00:00Z"
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class TokenizedDoc:
    """RawDoc + tokenization output. Returned by the orchestrator pipeline."""

    raw: RawDoc
    n_tokens: int
    token_ids: list[int]              # full token sequence (NO bos/eos between chunks)


@dataclass(slots=True)
class Skip:
    """Recorded reason a candidate was dropped. Streamed to skipped.jsonl."""

    source: str
    split: str
    reason: str
    detail: dict[str, Any] = field(default_factory=dict)
