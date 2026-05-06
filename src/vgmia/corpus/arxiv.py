"""arXiv loader.

Members  : papers submitted before `member_submitted_before`,
           categories cs.CL / cs.LG / stat.ML, sampled uniformly.

Non-members: papers submitted in [`nonmember_submitted_after`,
           `nonmember_submitted_before`), same categories.

For each paper we attempt full text via the e-print endpoint
(`https://export.arxiv.org/e-print/<id>`) which returns a tar/gz of
LaTeX source. We strip with pylatexenc; on failure we fall back to
title+abstract — that fallback usually fails the 5k-token length filter,
which is the desired behavior (full-text papers preferred).
"""
from __future__ import annotations

import gzip
import io
import logging
import re
import tarfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import requests
from pylatexenc.latex2text import LatexNodes2Text

from vgmia.corpus.dates import parse_iso, to_iso
from vgmia.corpus.hashing import doc_id_hash
from vgmia.corpus.types import RawDoc

log = logging.getLogger(__name__)

ARXIV_QUERY = "https://export.arxiv.org/api/query"
ARXIV_EPRINT = "https://export.arxiv.org/e-print/{id}"
USER_AGENT = "vgmia-testbed/0.1 (research; set CONTACT_EMAIL env var to override)"
HEADERS = {"User-Agent": USER_AGENT}
ATOM_NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

# arXiv API rate limit: 1 req / 3 s per their TOS. We sleep between paginated
# search calls and between e-print fetches.
THROTTLE_S = 3.5


def _search_window(
    *,
    cat: str,
    submitted_after: str | None,
    submitted_before: str | None,
    max_per_cat: int,
) -> Iterator[dict[str, Any]]:
    """Paginated arXiv API search restricted to a single category + date range."""
    parts = [f'cat:"{cat}"']
    if submitted_after or submitted_before:
        # arXiv supports submittedDate range as YYYYMMDDHHMM TO YYYYMMDDHHMM
        lo = (
            parse_iso(submitted_after).strftime("%Y%m%d%H%M")
            if submitted_after else "190001010000"
        )
        hi = (
            parse_iso(submitted_before).strftime("%Y%m%d%H%M")
            if submitted_before else "210001010000"
        )
        parts.append(f"submittedDate:[{lo} TO {hi}]")
    query = " AND ".join(parts)

    start = 0
    page = 200  # arXiv supports up to ~2000 but small pages are friendlier
    seen_ids: set[str] = set()
    while start < max_per_cat:
        params = {
            "search_query": query,
            "start": start,
            "max_results": min(page, max_per_cat - start),
            "sortBy": "submittedDate",
            "sortOrder": "ascending",
        }
        try:
            r = requests.get(ARXIV_QUERY, params=params, headers=HEADERS, timeout=60)
            r.raise_for_status()
        except requests.RequestException as e:
            log.warning("arxiv: search error (cat=%s start=%d): %s", cat, start, e)
            time.sleep(THROTTLE_S * 2)
            continue
        root = ET.fromstring(r.content)
        entries = root.findall("a:entry", ATOM_NS)
        if not entries:
            break
        for entry in entries:
            arxiv_id = _extract_id(entry)
            if not arxiv_id or arxiv_id in seen_ids:
                continue
            seen_ids.add(arxiv_id)
            yield _parse_entry(entry, arxiv_id)
        start += len(entries)
        time.sleep(THROTTLE_S)


def _extract_id(entry: ET.Element) -> str | None:
    raw = entry.findtext("a:id", default="", namespaces=ATOM_NS)
    # 'http://arxiv.org/abs/2403.01234v1' → '2403.01234'
    m = re.search(r"/abs/([^v]+?)(v\d+)?$", raw)
    return m.group(1) if m else None


def _parse_entry(entry: ET.Element, arxiv_id: str) -> dict[str, Any]:
    title = (entry.findtext("a:title", default="", namespaces=ATOM_NS) or "").strip()
    summary = (entry.findtext("a:summary", default="", namespaces=ATOM_NS) or "").strip()
    published = entry.findtext("a:published", default="", namespaces=ATOM_NS) or ""
    cats = [
        c.attrib.get("term", "") for c in entry.findall("a:category", ATOM_NS)
    ]
    return {
        "id": arxiv_id,
        "title": title,
        "abstract": summary,
        "submitted_at": published,
        "categories": cats,
    }


# --------------------------------------------------------------------------- #
# Full-text via e-print (LaTeX source)
# --------------------------------------------------------------------------- #


def _fetch_eprint_tex(arxiv_id: str, cache_dir: Path) -> str | None:
    """Download the e-print tar/gz and concatenate any .tex files inside."""
    cache_path = cache_dir / "arxiv_eprint" / f"{arxiv_id.replace('/', '_')}.bin"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        blob = cache_path.read_bytes()
    else:
        try:
            r = requests.get(
                ARXIV_EPRINT.format(id=arxiv_id),
                headers=HEADERS, timeout=60,
            )
        except requests.RequestException as e:
            log.warning("arxiv: e-print net error %s: %s", arxiv_id, e)
            return None
        if r.status_code != 200:
            return None
        blob = r.content
        cache_path.write_bytes(blob)

    # arXiv e-prints come back as either gzipped tar (most papers) or a
    # single gzipped tex file (some older ones). Try tar first, then gz.
    try:
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as tf:
            chunks: list[str] = []
            for m in tf.getmembers():
                if not m.isfile() or not m.name.endswith(".tex"):
                    continue
                f = tf.extractfile(m)
                if f is None:
                    continue
                try:
                    chunks.append(f.read().decode("utf-8", errors="replace"))
                except Exception:
                    continue
            return "\n\n".join(chunks) if chunks else None
    except (tarfile.ReadError, EOFError):
        pass

    try:
        return gzip.decompress(blob).decode("utf-8", errors="replace")
    except OSError:
        return None


_DROP_LATEX_PREAMBLE = re.compile(r"%.*$", re.MULTILINE)


def _strip_latex(tex: str) -> str | None:
    tex = _DROP_LATEX_PREAMBLE.sub("", tex)
    try:
        return LatexNodes2Text(strict_latex_spaces=False).latex_to_text(tex)
    except Exception as e:
        log.debug("arxiv: latex strip failed: %s", e)
        return None


# --------------------------------------------------------------------------- #
# Public iterators
# --------------------------------------------------------------------------- #


def _yield_papers(
    cfg: dict[str, Any],
    split: str,
    *,
    submitted_after: str | None,
    submitted_before: str | None,
    target_n: int,
    oversample: float,
    cache_dir: Path,
) -> Iterator[RawDoc]:
    cap = int(target_n * oversample)
    per_cat_cap = (cap // max(1, len(cfg["categories"]))) + 1
    yielded = 0
    # Cross-listed papers (e.g. cs.CL ∩ cs.LG) appear once per searched
    # category. Dedupe by arxiv_id across the whole loader pass.
    seen_ids: set[str] = set()
    for cat in cfg["categories"]:
        for entry in _search_window(
            cat=cat,
            submitted_after=submitted_after,
            submitted_before=submitted_before,
            max_per_cat=per_cat_cap,
        ):
            if entry["id"] in seen_ids:
                continue
            seen_ids.add(entry["id"])
            full_text = None
            if cfg.get("try_eprint", True):
                tex = _fetch_eprint_tex(entry["id"], cache_dir)
                if tex is not None:
                    full_text = _strip_latex(tex)
                time.sleep(THROTTLE_S)
            text_kind = "fulltext"
            if not full_text:
                # Fallback: title + abstract. Will likely fail the 5k filter.
                full_text = f"{entry['title']}\n\n{entry['abstract']}"
                text_kind = "abstract"

            yield RawDoc(
                doc_id=doc_id_hash("arxiv", entry["id"]),
                source="arxiv",
                split=split,
                text=full_text,
                created_at=to_iso(parse_iso(entry["submitted_at"])),
                metadata={
                    "arxiv_id": entry["id"],
                    "title": entry["title"],
                    "primary_category": cat,
                    "categories": entry["categories"],
                    "text_kind": text_kind,
                },
            )
            yielded += 1
            if yielded >= cap:
                return


def fetch_members(
    cfg: dict[str, Any],
    *,
    target_n: int,
    oversample: float,
    cache_dir: Path,
) -> Iterator[RawDoc]:
    yield from _yield_papers(
        cfg, "member_candidate",
        submitted_after=None,
        submitted_before=cfg["member_submitted_before"],
        target_n=target_n, oversample=oversample, cache_dir=cache_dir,
    )


def fetch_nonmembers(
    cfg: dict[str, Any],
    *,
    target_n: int,
    oversample: float,
    cache_dir: Path,
) -> Iterator[RawDoc]:
    yield from _yield_papers(
        cfg, "nonmember",
        submitted_after=cfg["nonmember_submitted_after"],
        submitted_before=cfg["nonmember_submitted_before"],
        target_n=target_n, oversample=oversample, cache_dir=cache_dir,
    )
