"""Stable doc_id hashing. Deterministic across runs and machines."""
from __future__ import annotations

import hashlib


def doc_id_hash(source: str, key: str) -> str:
    """16-hex-char id derived from (source, key). Stable across runs.

    `key` is a domain-specific natural key — e.g. Wikipedia page id,
    arXiv submission id, GitHub repo full_name. Mixing in `source`
    prevents collisions between domains that happen to share a key.
    """
    h = hashlib.sha256(f"{source}::{key}".encode("utf-8")).hexdigest()
    return h[:16]
