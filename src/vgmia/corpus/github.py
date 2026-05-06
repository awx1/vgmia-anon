"""GitHub READMEs.

Members  : repos with first commit before `member_first_commit_before`
           AND >= `member_min_stars` stars by that date. README captured
           at the latest commit on/before `member_readme_at`.

Non-members: repos created on/after `nonmember_created_after`. README
           captured at HEAD if the repo is at least `nonmember_min_age_days`
           old at sample time (avoids near-empty boilerplate readmes).

Search uses GitHub's repository search; star-count windows are walked to
sidestep the 1000-result cap. README at a given date uses the commits API
(`?until=<date>&path=README.md`) to find the latest README-touching commit
and the contents API at that ref.

Requires GH_TOKEN — without it the search endpoint allows ~10 req/min,
which is far too slow for a 25 000-result funnel.
"""
from __future__ import annotations

import base64
import logging
import os
import re
import time
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from vgmia.corpus.dates import parse_iso, to_iso
from vgmia.corpus.hashing import doc_id_hash
from vgmia.corpus.types import RawDoc

log = logging.getLogger(__name__)

GH_API = "https://api.github.com"
USER_AGENT = "vgmia-testbed/0.1 (research; set CONTACT_EMAIL env var to override)"


def _headers() -> dict[str, str]:
    h = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": USER_AGENT,
    }
    tok = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    else:
        log.warning("GH_TOKEN not set — GitHub rate limit is ~10 req/min, P1 will crawl")
    return h


def _gh_get(url: str, *, params: dict[str, Any] | None = None) -> Any:
    """Tiny wrapper around requests.get with retry on 5xx and rate-limit sleeping."""
    for attempt in range(5):
        r = requests.get(url, params=params, headers=_headers(), timeout=60)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 403 and "rate limit" in r.text.lower():
            reset = int(r.headers.get("X-RateLimit-Reset", "0"))
            wait = max(reset - int(time.time()), 5)
            log.warning("gh: rate-limited; sleeping %ds", wait)
            time.sleep(min(wait, 120))
            continue
        if r.status_code in (500, 502, 503, 504):
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 404:
            return None
        r.raise_for_status()
    return None


def _search_repos_window(query: str, max_results: int) -> Iterator[dict[str, Any]]:
    """Walk repository search by star windows to dodge the 1000-result cap.

    `query` is the base query string (e.g. 'created:<2024-04-01'). We
    bucket by stars range; each query returns up to 1000 results.

    GitHub search is not perfectly stable across paginated calls and the
    same repo can drift between adjacent star bands during a long crawl,
    so we dedupe on full_name across the whole walk.
    """
    yielded = 0
    seen: set[str] = set()
    star_bands = [(100, 199), (200, 499), (500, 999), (1000, 4999), (5000, 999_999)]
    for lo, hi in star_bands:
        if yielded >= max_results:
            return
        q = f"{query} stars:{lo}..{hi}"
        log.info("gh: search '%s'", q)
        for page in range(1, 11):  # 1000 cap = 10 * 100
            data = _gh_get(
                f"{GH_API}/search/repositories",
                params={"q": q, "per_page": 100, "page": page, "sort": "stars"},
            )
            if not data or "items" not in data:
                break
            items = data["items"]
            if not items:
                break
            for repo in items:
                full = repo.get("full_name")
                if full in seen:
                    continue
                seen.add(full)
                yield repo
                yielded += 1
                if yielded >= max_results:
                    return
            time.sleep(1)  # be gentle


# --------------------------------------------------------------------------- #
# README at a specific date
# --------------------------------------------------------------------------- #


def _readme_at(owner: str, repo: str, until_iso: str | None) -> tuple[str, str] | None:
    """Return (readme_text, ref_sha) for README.md at the latest commit
    on/before `until_iso` (or HEAD if None). None if no README is found.
    """
    params: dict[str, Any] = {"path": "README.md", "per_page": 1}
    if until_iso is not None:
        params["until"] = until_iso
    commits = _gh_get(f"{GH_API}/repos/{owner}/{repo}/commits", params=params)
    if not commits:
        return None
    sha = commits[0]["sha"]
    contents = _gh_get(
        f"{GH_API}/repos/{owner}/{repo}/contents/README.md", params={"ref": sha}
    )
    if not contents:
        return None
    encoding = contents.get("encoding")
    raw = contents.get("content", "")
    if encoding == "base64":
        try:
            text = base64.b64decode(raw).decode("utf-8", errors="replace")
        except Exception:
            return None
    else:
        text = raw
    return text, sha


_BADGE_PAT = re.compile(r"!\[[^\]]*\]\([^)]+\)")
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)


def _clean_readme(md: str) -> str:
    """Light markdown cleanup. Keep code blocks — they're real text."""
    md = _HTML_COMMENT.sub("", md)
    md = _BADGE_PAT.sub("", md)
    return md.strip()


# --------------------------------------------------------------------------- #
# Public iterators
# --------------------------------------------------------------------------- #


def fetch_members(
    cfg: dict[str, Any],
    *,
    target_n: int,
    oversample: float,
    cache_dir: Path,
) -> Iterator[RawDoc]:
    cap = int(target_n * oversample)
    base_q = (
        f"created:<{cfg['member_first_commit_before']} "
        f"stars:>={cfg['member_min_stars']}"
    )
    until = parse_iso(cfg["member_readme_at"])
    yielded = 0
    for repo in _search_repos_window(base_q, max_results=cap):
        owner = repo["owner"]["login"]
        name = repo["name"]
        full = repo["full_name"]
        got = _readme_at(owner, name, to_iso(until))
        if got is None:
            continue
        readme, sha = got
        text = _clean_readme(readme)
        yield RawDoc(
            doc_id=doc_id_hash("github", full),
            source="github",
            split="member_candidate",
            text=text,
            created_at=to_iso(parse_iso(repo["created_at"])),
            metadata={
                "full_name": full,
                "stars": repo.get("stargazers_count"),
                "html_url": repo.get("html_url"),
                "readme_ref": sha,
                "readme_at": to_iso(until),
            },
        )
        yielded += 1
        if yielded >= cap:
            return


def fetch_nonmembers(
    cfg: dict[str, Any],
    *,
    target_n: int,
    oversample: float,
    cache_dir: Path,
) -> Iterator[RawDoc]:
    cap = int(target_n * oversample)
    # No upper bound on creation; lower bound 60 days before the run so the
    # min_age_days filter has something to bite on.
    base_q = f"created:>={cfg['nonmember_created_after']}"
    min_age = int(cfg["nonmember_min_age_days"])
    yielded = 0
    now = datetime.now(timezone.utc)
    for repo in _search_repos_window(base_q, max_results=cap):
        created = parse_iso(repo["created_at"])
        age_days = (now - created).days
        if age_days < min_age:
            continue
        owner = repo["owner"]["login"]
        name = repo["name"]
        full = repo["full_name"]
        got = _readme_at(owner, name, until_iso=None)  # HEAD
        if got is None:
            continue
        readme, sha = got
        text = _clean_readme(readme)
        yield RawDoc(
            doc_id=doc_id_hash("github", full),
            source="github",
            split="nonmember",
            text=text,
            created_at=to_iso(created),
            metadata={
                "full_name": full,
                "stars": repo.get("stargazers_count"),
                "html_url": repo.get("html_url"),
                "readme_ref": sha,
                "readme_at": "HEAD",
                "age_days_at_capture": age_days,
            },
        )
        yielded += 1
        if yielded >= cap:
            return
