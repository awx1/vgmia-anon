"""Tiny env loader. Reads .env at the repo root if present.

Imported at the top of each script so HF_TOKEN / GH_TOKEN are available
without requiring the user to `source .env` manually. Real env vars
already set in the shell take precedence (override=False).
"""
from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)


def load_env(start: Path | None = None) -> Path | None:
    """Walk parents from `start` until a `.env` file is found; load it.

    Returns the path that was loaded, or None if no .env was found. Existing
    env vars are NOT overridden — the shell wins, .env is the fallback.
    """
    try:
        from dotenv import load_dotenv
    except ImportError:
        log.warning("python-dotenv not installed; .env will not be auto-loaded")
        return None

    here = (start or Path(__file__).resolve()).parent
    for d in [here, *here.parents]:
        candidate = d / ".env"
        if candidate.is_file():
            load_dotenv(candidate, override=False)
            log.debug("loaded env from %s", candidate)
            return candidate
    return None
