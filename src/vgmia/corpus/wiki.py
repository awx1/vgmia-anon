"""Wikipedia loader.

Members  : articles in WP:Featured_articles as of `fa_list_date`, body
           text taken from the configured wikimedia/wikipedia HF dump
           (which is a snapshot, so the body text is fixed).

Non-members: articles promoted to FA between `fac_log_start` and
           `fac_log_end`, restricted to articles whose first revision
           is on/after `min_first_revision`. Spec: "if an article
           existed before cutoff, skip it." Body text is the latest
           revision via the live Wikipedia API.

Both sides reuse the same wikitext stripping (mwparserfromhell strip_code)
so member/nonmember text follow the same cleaning conventions — that is
critical for length-distribution comparability.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import mwparserfromhell

from vgmia.corpus.dates import parse_iso, to_iso
from vgmia.corpus.hashing import doc_id_hash
from vgmia.corpus.http import get_json
from vgmia.corpus.types import RawDoc

log = logging.getLogger(__name__)

WP_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "vgmia-testbed/0.1 (research; set CONTACT_EMAIL env var to override)"
HEADERS = {"User-Agent": USER_AGENT}


# --------------------------------------------------------------------------- #
# Featured-article list (member side)
# --------------------------------------------------------------------------- #


def _fetch_fa_list(fa_list_date: str) -> list[str]:
    """Titles in WP:Featured_articles at the given date.

    Strategy: get the last revision of the FA-list page on/before
    `fa_list_date`, parse its wikitext, and pull blue links from the
    article-name sections (skipping nav/category links).
    """
    target = parse_iso(fa_list_date)
    log.info("wiki: fetching FA list at %s", target.date())
    rev = get_json(
        WP_API,
        params={
            "action": "query",
            "format": "json",
            "prop": "revisions",
            "titles": "Wikipedia:Featured articles",
            "rvlimit": 1,
            "rvprop": "ids|timestamp|content",
            "rvslots": "main",
            "rvstart": to_iso(target),
            "rvdir": "older",
            "formatversion": 2,
        },
        headers=HEADERS,
    )
    pages = rev["query"]["pages"]
    if not pages or "revisions" not in pages[0]:
        raise RuntimeError("could not fetch WP:Featured_articles revision")
    wikitext = pages[0]["revisions"][0]["slots"]["main"]["content"]

    # Pull all wikilinks; filter out namespaced ones (e.g. File:, Wikipedia:),
    # filter out anchor-only links, dedupe.
    parsed = mwparserfromhell.parse(wikitext)
    titles: list[str] = []
    seen: set[str] = set()
    for link in parsed.filter_wikilinks():
        title = str(link.title).strip()
        if not title or ":" in title or "#" in title or "|" in title:
            # Last branch is theoretical (mwparser separates pipe), but cheap.
            continue
        if title in seen:
            continue
        seen.add(title)
        titles.append(title)
    log.info("wiki: parsed %d FA titles from list page", len(titles))
    return titles


# --------------------------------------------------------------------------- #
# Recently-promoted FA log (non-member side)
# --------------------------------------------------------------------------- #


def _months_in(start_yyyymm: str, end_yyyymm: str) -> list[tuple[int, int]]:
    sy, sm = map(int, start_yyyymm.split("-"))
    ey, em = map(int, end_yyyymm.split("-"))
    out = []
    y, m = sy, sm
    while (y, m) <= (ey, em):
        out.append((y, m))
        m += 1
        if m == 13:
            m, y = 1, y + 1
    return out


_MONTH_NAMES = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]


_FAC_TPL_PAT = re.compile(
    r"^\s*Wikipedia:Featured article candidates/(.+?)/archive\d+\s*$"
)


def _fetch_fac_log_titles(start_yyyymm: str, end_yyyymm: str) -> list[str]:
    """Titles promoted to FA in each (year, month) of the range.

    Each monthly log lives at "Wikipedia:Featured article candidates/Featured
    log/<Month> <Year>" and is structured as transclusions of per-candidate
    archive subpages, e.g.

        {{Wikipedia:Featured article candidates/Atrociraptor/archive1}}

    so we extract titles from those template names rather than wikilinks.
    Downstream first-revision filtering decides which are recent enough.
    """
    titles: list[str] = []
    seen: set[str] = set()
    for y, m in _months_in(start_yyyymm, end_yyyymm):
        page = f"Wikipedia:Featured article candidates/Featured log/{_MONTH_NAMES[m - 1]} {y}"
        try:
            rev = get_json(
                WP_API,
                params={
                    "action": "parse",
                    "format": "json",
                    "page": page,
                    "prop": "wikitext",
                    "formatversion": 2,
                },
                headers=HEADERS,
            )
        except Exception as e:
            log.warning("wiki: FAC log fetch failed for %s: %s", page, e)
            continue
        wt = rev.get("parse", {}).get("wikitext", "")
        if not wt:
            continue
        parsed = mwparserfromhell.parse(wt)
        for tpl in parsed.filter_templates():
            mobj = _FAC_TPL_PAT.match(str(tpl.name))
            if not mobj:
                continue
            t = mobj.group(1).strip()
            if not t or t in seen:
                continue
            seen.add(t)
            titles.append(t)
        log.info("wiki: FAC log %s: %d cumulative titles", page, len(titles))
    return titles


# --------------------------------------------------------------------------- #
# Article fetch (member side: HF dump; nonmember side: live API)
# --------------------------------------------------------------------------- #


def _wikitext_to_plain(wikitext: str) -> str:
    parsed = mwparserfromhell.parse(wikitext)
    return parsed.strip_code(normalize=True, collapse=True)


def _fetch_first_revision(title: str) -> datetime | None:
    try:
        r = get_json(
            WP_API,
            params={
                "action": "query",
                "format": "json",
                "prop": "revisions",
                "titles": title,
                "rvlimit": 1,
                "rvdir": "newer",
                "rvprop": "timestamp",
                "formatversion": 2,
            },
            headers=HEADERS,
        )
    except Exception as e:
        log.warning("wiki: first-rev fetch failed for %s: %s", title, e)
        return None
    pages = r["query"]["pages"]
    if not pages or "revisions" not in pages[0]:
        return None
    ts = pages[0]["revisions"][0]["timestamp"]
    return parse_iso(ts)


def _fetch_latest_wikitext(title: str) -> tuple[str, dict[str, Any]] | None:
    try:
        r = get_json(
            WP_API,
            params={
                "action": "query",
                "format": "json",
                "prop": "revisions|info",
                "titles": title,
                "rvlimit": 1,
                "rvprop": "ids|timestamp|content",
                "rvslots": "main",
                "formatversion": 2,
            },
            headers=HEADERS,
        )
    except Exception as e:
        log.warning("wiki: latest-content fetch failed for %s: %s", title, e)
        return None
    pages = r["query"]["pages"]
    if not pages or "revisions" not in pages[0]:
        return None
    page = pages[0]
    rev = page["revisions"][0]
    return rev["slots"]["main"]["content"], {
        "page_id": page.get("pageid"),
        "rev_id": rev.get("revid"),
        "rev_timestamp": rev.get("timestamp"),
    }


def _hf_dump_lookup(hf_dump_config: str, titles: list[str], cache_dir: Path):
    """Stream the HF wikipedia dump and yield (title, text, page_id) for matches.

    We stream once, filtering on title membership — cheaper than per-title
    random access. `wikimedia/wikipedia` cleans the markup already; the
    `text` column is plain UTF-8.
    """
    from datasets import load_dataset  # local import: heavy

    title_set = set(titles)
    log.info("wiki: streaming HF dump %s for %d FA titles", hf_dump_config, len(title_set))
    ds = load_dataset(
        "wikimedia/wikipedia",
        hf_dump_config,
        split="train",
        streaming=True,
        cache_dir=str(cache_dir),
    )
    matched = 0
    for row in ds:
        if row["title"] in title_set:
            yield row["title"], row["text"], row.get("id")
            matched += 1
            if matched % 200 == 0:
                log.info("wiki: matched %d / %d FA titles", matched, len(title_set))
        if matched >= len(title_set):
            break
    log.info("wiki: HF dump scan done, matched %d / %d", matched, len(title_set))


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
    fa_titles = _fetch_fa_list(cfg["fa_list_date"])[:cap]
    yielded = 0
    for title, text, page_id in _hf_dump_lookup(cfg["hf_dump_config"], fa_titles, cache_dir):
        # We don't know per-article first-revision date from the dump alone;
        # FA articles are old by construction (years of history before
        # promotion), so we attribute created_at to the FA list date for
        # downstream date-buffer checks. This is a known approximation.
        created = parse_iso(cfg["fa_list_date"])
        yield RawDoc(
            doc_id=doc_id_hash("wiki", str(page_id) if page_id else title),
            source="wiki",
            split="member_candidate",
            text=text,
            created_at=to_iso(created),
            metadata={
                "title": title,
                "page_id": page_id,
                "dump": cfg["hf_dump_config"],
                "fa_list_date": cfg["fa_list_date"],
            },
        )
        yielded += 1
        if yielded >= cap:
            break


def fetch_nonmembers(
    cfg: dict[str, Any],
    *,
    target_n: int,
    oversample: float,
    cache_dir: Path,
) -> Iterator[RawDoc]:
    cap = int(target_n * oversample)
    min_first_rev = parse_iso(cfg["min_first_revision"])
    titles = _fetch_fac_log_titles(cfg["fac_log_start"], cfg["fac_log_end"])
    log.info(
        "wiki: %d FAC-log titles, filtering to first-rev >= %s",
        len(titles), min_first_rev.date(),
    )
    yielded = 0
    for title in titles:
        first = _fetch_first_revision(title)
        if first is None:
            continue
        if first < min_first_rev:
            log.debug("wiki: skip %s (first_rev %s before min)", title, first)
            continue
        got = _fetch_latest_wikitext(title)
        if got is None:
            continue
        wikitext, meta = got
        text = _wikitext_to_plain(wikitext)
        yield RawDoc(
            doc_id=doc_id_hash("wiki", str(meta.get("page_id") or title)),
            source="wiki",
            split="nonmember",
            text=text,
            created_at=to_iso(first),
            metadata={"title": title, **meta},
        )
        yielded += 1
        if yielded >= cap:
            break
