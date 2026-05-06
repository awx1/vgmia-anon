"""Length filter and per-domain length-distribution balancing."""
from __future__ import annotations

import logging
import random
from collections import defaultdict

import numpy as np
from scipy.stats import ks_2samp

log = logging.getLogger(__name__)


def length_filter(n_tokens: int, lo: int, hi: int) -> bool:
    return lo <= n_tokens <= hi


def ks_statistic(a: list[int], b: list[int]) -> float:
    """Two-sample KS on (log) token counts. Used per-domain.

    We log-transform so very-long-tail outliers don't dominate the stat;
    this is the standard treatment for skewed length distributions.
    """
    if not a or not b:
        return 1.0
    la = np.log1p(np.asarray(a, dtype=float))
    lb = np.log1p(np.asarray(b, dtype=float))
    return float(ks_2samp(la, lb).statistic)


def balance_by_length(
    docs_with_lengths: list[tuple[object, int]],
    splits: list[str],
    *,
    n_bins: int = 12,
    rng: random.Random,
) -> list[tuple[object, int]]:
    """Stratified down-sample so member and non-member length histograms
    align within each domain.

    Splits the (member, nonmember) pool into log-spaced length bins; for
    each bin keeps min(n_member, n_nonmember) of each split, sampled
    uniformly without replacement. This is the standard remedy for
    distribution-shift confounding in MIA.
    """
    by_split: dict[str, list[tuple[object, int]]] = defaultdict(list)
    for (doc, n), s in zip(docs_with_lengths, splits, strict=True):
        by_split[s].append((doc, n))

    if not by_split.get("member_candidate") or not by_split.get("nonmember"):
        log.warning("balance_by_length: missing one of the splits, skipping balancing")
        return docs_with_lengths

    all_lengths = [n for _, n in docs_with_lengths]
    edges = np.geomspace(min(all_lengths), max(all_lengths) + 1, n_bins + 1)

    def bin_idx(n: int) -> int:
        # Right-edge inclusive in last bin; clamp at last index.
        return min(int(np.searchsorted(edges, n, side="right") - 1), n_bins - 1)

    members_by_bin: dict[int, list[tuple[object, int]]] = defaultdict(list)
    nonmembers_by_bin: dict[int, list[tuple[object, int]]] = defaultdict(list)
    for d, n in by_split["member_candidate"]:
        members_by_bin[bin_idx(n)].append((d, n))
    for d, n in by_split["nonmember"]:
        nonmembers_by_bin[bin_idx(n)].append((d, n))

    kept: list[tuple[object, int]] = []
    for b in range(n_bins):
        m = members_by_bin.get(b, [])
        nm = nonmembers_by_bin.get(b, [])
        k = min(len(m), len(nm))
        if k == 0:
            continue
        kept.extend(rng.sample(m, k))
        kept.extend(rng.sample(nm, k))
    log.info(
        "balance_by_length: kept %d (was %d members + %d nonmembers)",
        len(kept), len(by_split["member_candidate"]), len(by_split["nonmember"]),
    )
    return kept
