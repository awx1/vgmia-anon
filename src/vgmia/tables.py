"""Paper tables for P6.

Each function takes a path to the source artifact and an output path,
writes a LaTeX file via pandas.to_latex (escape=False, float_format),
and returns a provenance dict mapping each table cell to the (path,
row_index) where the value comes from.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _ci_str(value: float, lo: float, hi: float, fmt: str = "{:.3f}") -> str:
    if any(np.isnan(x) for x in (value, lo, hi)):
        return "—"
    return f"{fmt.format(value)} [{fmt.format(lo)}, {fmt.format(hi)}]"


def render_t1(
    results_json: Path,
    headline_json: Path,
    out_path: Path,
) -> dict:
    """T1 — Main results.

    Rows: aggregator (mean, geometric_mean, trimmed_mean, lr_test).
    Columns: AUC, TPR@1%FPR, TPR@10%FPR with 95% CIs.
    Headline cell (domain=arxiv, signal=min_k_pct_plus_20,
    reference=vg_minus_llama3); only aggregator varies.
    """
    res = pd.read_json(results_json)
    HEADLINE_DOMAIN = "arxiv"
    HEADLINE_SIGNAL = "min_k_pct_plus_20"
    HEADLINE_REF = "vg_minus_llama3"
    AGG_ORDER = ["mean", "geometric_mean", "trimmed_mean", "lr_test"]
    AGG_LABELS = {
        "mean": "mean",
        "geometric_mean": "geometric\\_mean",
        "trimmed_mean": "trimmed\\_mean",
        "lr_test": "\\textbf{lr\\_test (headline)}",
    }

    rows = []
    provenance_rows = []
    for agg in AGG_ORDER:
        m = res[
            (res.domain == HEADLINE_DOMAIN)
            & (res.signal == HEADLINE_SIGNAL)
            & (res.reference == HEADLINE_REF)
            & (res.aggregator == agg)
        ]
        if len(m) != 1:
            continue
        rec = m.iloc[0]
        # Source-row-index in results.json (1-indexed list position).
        src_idx = int(m.index[0])
        rows.append({
            "Aggregator": AGG_LABELS[agg],
            "AUC": _ci_str(rec["auc"], rec["ci_lo"], rec["ci_hi"]),
            "TPR @ FPR=1\\%": (
                "—" if np.isnan(rec.get("tpr_at_fpr_001", np.nan))
                else f"{rec['tpr_at_fpr_001']:.3f}"
            ),
            "TPR @ FPR=10\\%": (
                "—" if np.isnan(rec.get("tpr_at_fpr_01", np.nan))
                else f"{rec['tpr_at_fpr_01']:.3f}"
            ),
        })
        provenance_rows.append({
            "table_row": agg,
            "source_path": str(results_json),
            "row_index": src_idx,
            "filter": {
                "domain": HEADLINE_DOMAIN, "signal": HEADLINE_SIGNAL,
                "reference": HEADLINE_REF, "aggregator": agg,
            },
            "values": {
                "auc": float(rec["auc"]) if not np.isnan(rec["auc"]) else None,
                "ci_lo": float(rec["ci_lo"]) if not np.isnan(rec["ci_lo"]) else None,
                "ci_hi": float(rec["ci_hi"]) if not np.isnan(rec["ci_hi"]) else None,
                "tpr_at_fpr_001": (
                    float(rec["tpr_at_fpr_001"])
                    if not np.isnan(rec.get("tpr_at_fpr_001", np.nan)) else None
                ),
                "tpr_at_fpr_01": (
                    float(rec["tpr_at_fpr_01"])
                    if not np.isnan(rec.get("tpr_at_fpr_01", np.nan)) else None
                ),
            },
        })

    df = pd.DataFrame(rows)

    # LaTeX with caption + label. n_member, n_nonmember from headline.json.
    import json as _json
    hl = _json.load(open(headline_json))["headline"]
    n_m, n_nm = hl["n_member_docs"], hl["n_nonmember_docs"]

    latex_body = df.to_latex(
        index=False,
        escape=False,
        column_format="l c c c",
    )
    latex = (
        "% Table T1: main results — pre-registered headline cell\n"
        "% Source: artifacts/p3_scores/results.json\n"
        "% Domain=arxiv, signal=min_k_pct_plus_20, reference=vg_minus_llama3\n"
        f"% n_member_docs={n_m}, n_nonmember_docs={n_nm}\n"
        "\\begin{table}\n"
        "\\centering\n"
        "\\caption{Document-level MIA on VaultGemma-1B (arxiv, "
        f"$n_{{m}} = n_{{nm}} = {n_m}$). "
        "Pre-registered headline cell: signal Min-K\\%++ ($k = 20$), "
        "reference $\\text{vg} - \\text{Llama-3}$. "
        "Bracketed numbers are bootstrap 95\\% CIs ($n_{boot}=10{,}000$, "
        "doc-level resampling). Aggregator \\texttt{lr\\_test} is the "
        "pre-registered choice (bold).}\n"
        "\\label{tab:t1_main_results}\n"
        + latex_body
        + "\\end{table}\n"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(latex)

    return {
        "table": "T1",
        "data_sources": [
            {"path": str(results_json),
             "filter": {
                 "domain": HEADLINE_DOMAIN, "signal": HEADLINE_SIGNAL,
                 "reference": HEADLINE_REF,
             },
             "rows": provenance_rows},
            {"path": str(headline_json),
             "fields_used": ["headline.n_member_docs",
                             "headline.n_nonmember_docs"]},
        ],
        "output": [str(out_path)],
    }
