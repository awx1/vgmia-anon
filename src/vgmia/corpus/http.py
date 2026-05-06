"""HTTP helpers used by the loaders. Minimal — retry + throttle, no fancy magic."""
from __future__ import annotations

import logging
import time
from typing import Any

import requests

log = logging.getLogger(__name__)


def get_json(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
    max_retries: int = 4,
    backoff: float = 2.0,
) -> Any:
    """GET → JSON, with bounded retry on 5xx / network errors.

    402/403/404 are NOT retried — those are application-level (gated /
    missing) and the caller decides whether to skip the doc.
    """
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                wait = backoff ** attempt
                log.warning("retryable %d on %s, sleeping %.1fs", r.status_code, url, wait)
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()
        except (requests.ConnectionError, requests.Timeout) as e:
            last_exc = e
            wait = backoff ** attempt
            log.warning("net error on %s (%s), sleeping %.1fs", url, e, wait)
            time.sleep(wait)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"max retries exhausted for {url}")


def get_bytes(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
    max_retries: int = 3,
    backoff: float = 2.0,
) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            r = requests.get(url, headers=headers, timeout=timeout, stream=False)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(backoff ** attempt)
                continue
            r.raise_for_status()
            return r.content
        except (requests.ConnectionError, requests.Timeout) as e:
            last_exc = e
            time.sleep(backoff ** attempt)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"max retries exhausted for {url}")
