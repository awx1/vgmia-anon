"""Paper figures for P6.

Each function takes a path to the relevant source artifact(s) and a
matplotlib Axes/Figure (or output path), and produces the figure
following the conventions in `docs/paper_outline.md` Figures section.

Conventions:
  - matplotlib + seaborn-v0_8-paper, color-blind-safe Okabe-Ito palette
  - single-column NeurIPS width 3.25in, double-column 7in
  - readable in grayscale (use both color and shape/hatching)

Provenance: every numerical value plotted is traceable to a parquet/
JSON row; the orchestrator (scripts/p6_render.py) writes the
provenance map to artifacts/p6_figures/provenance.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Okabe-Ito palette (colorblind-safe).
OI = {
    "blue":   "#0072B2",
    "orange": "#E69F00",
    "green":  "#009E73",
    "yellow": "#F0E442",
    "skyblue": "#56B4E9",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "black":  "#000000",
}


def _setup_paper_style():
    """Apply seaborn-v0_8-paper rcParams + global font tweaks."""
    plt.style.use("seaborn-v0_8-paper")
    plt.rcParams.update({
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8,
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


# ---------------------------------------------------------------------------
# F1 — Headline AUC + ROC
# ---------------------------------------------------------------------------


def render_f1(
    results_json: Path,
    out_stem: Path,
    headline_per_doc_parquet: Path | None = None,
) -> dict:
    """F1: paired bar chart of headline AUC across 3 references, plus
    ROC curve for the headline configuration if per-doc scores are
    available.

    Returns a provenance dict mapping each plotted value to its source.
    """
    _setup_paper_style()

    # Load all P3 results, filter to the headline cell's signal +
    # aggregator across all three references.
    res = pd.read_json(results_json)
    HEADLINE_DOMAIN = "arxiv"
    HEADLINE_SIGNAL = "min_k_pct_plus_20"
    HEADLINE_AGG = "lr_test"
    REFS = ["vg_only", "vg_minus_g2", "vg_minus_llama3"]
    REF_LABELS = {
        "vg_only": "vg_only\n(no reference)",
        "vg_minus_g2": "vg − Gemma-2\n(same-cutoff)",
        "vg_minus_llama3": "vg − Llama-3\n(cross-cutoff,\nheadline)",
    }

    bar_rows = []
    for ref in REFS:
        m = res[
            (res.domain == HEADLINE_DOMAIN)
            & (res.signal == HEADLINE_SIGNAL)
            & (res.aggregator == HEADLINE_AGG)
            & (res.reference == ref)
        ]
        if len(m) == 1 and not np.isnan(m.iloc[0]["auc"]):
            bar_rows.append({
                "reference": ref,
                "auc": float(m.iloc[0]["auc"]),
                "ci_lo": float(m.iloc[0]["ci_lo"]),
                "ci_hi": float(m.iloc[0]["ci_hi"]),
                "headline": bool(m.iloc[0]["headline"]),
            })
        # Skip references that have NaN AUC for this signal — Min-K%++
        # is not extracted on Gemma-2-2B, so vg_minus_g2 is not
        # computable. The caption documents this.
    bar_df = pd.DataFrame(bar_rows)
    bar_df = bar_df.reset_index(drop=True)

    # Two-panel layout: bar chart + ROC. If per-doc scores not provided,
    # fall back to bar chart only.
    have_roc = (headline_per_doc_parquet is not None
                  and Path(headline_per_doc_parquet).exists())
    if have_roc:
        fig, (ax_bar, ax_roc) = plt.subplots(
            1, 2, figsize=(7.0, 3.6), gridspec_kw={"width_ratios": [1, 1]}
        )
    else:
        fig, ax_bar = plt.subplots(figsize=(3.8, 3.6))
        ax_roc = None

    # --- (a) Bar chart ---
    x = np.arange(len(bar_df))
    aucs = bar_df["auc"].to_numpy()
    yerr_lo = aucs - bar_df["ci_lo"].to_numpy()
    yerr_hi = bar_df["ci_hi"].to_numpy() - aucs
    colors = [OI["skyblue"] if not h else OI["vermillion"]
              for h in bar_df["headline"]]
    edge_widths = [0.8 if not h else 1.6 for h in bar_df["headline"]]
    bars = ax_bar.bar(
        x, aucs, color=colors, edgecolor="black",
        linewidth=edge_widths, width=0.6, zorder=3,
    )
    ax_bar.errorbar(
        x, aucs, yerr=[yerr_lo, yerr_hi], fmt="none",
        ecolor="black", capsize=3, capthick=1, lw=1, zorder=4,
    )
    ax_bar.axhline(0.5, color="grey", linestyle=":", linewidth=0.8, zorder=1)
    for xi, ai in zip(x, aucs):
        ax_bar.text(xi, ai + 0.005, f"{ai:.3f}",
                     ha="center", va="bottom", fontsize=7.5, zorder=5)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([REF_LABELS[r] for r in bar_df["reference"]],
                           fontsize=7.8)
    ax_bar.set_ylabel("Doc-level MIA AUC")
    ax_bar.set_ylim(0.4, max(0.78, bar_df["ci_hi"].max() + 0.05))
    ax_bar.set_title("(a) Headline cell: AUC across references",
                      fontsize=9.5, loc="left", pad=4)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)
    # Mark headline annotation.
    headline_idx = bar_df.index[bar_df["headline"]].tolist()
    if headline_idx:
        idx = headline_idx[0]
        # Place annotation toward the left of the headline bar.
        ax_bar.annotate(
            "pre-registered\nheadline",
            xy=(idx, bar_df.loc[idx, "auc"]),
            xytext=(max(idx - 0.7, -0.3), 0.72),
            arrowprops=dict(arrowstyle="->", color=OI["vermillion"],
                              lw=0.9, alpha=0.85),
            fontsize=7.5, color=OI["vermillion"], ha="left",
        )
    # Footnote on the bar panel: vg_minus_g2 not computable for
    # Min-K%++ (Llama-3 has Min-K%++; Gemma-2 only has nll_mean →
    # cross-signal subtraction blocked).
    ax_bar.text(
        0.02, -0.20,
        "Note: vg − Gemma-2 is not shown for Min-K%++ — Gemma-2 P2\n"
        "extracted only nll_mean; cross-signal subtraction is blocked.",
        transform=ax_bar.transAxes, fontsize=6.6, style="italic",
        color="#444", va="top", ha="left",
    )

    # --- (b) ROC curve ---
    if have_roc:
        per_doc = pd.read_parquet(headline_per_doc_parquet)
        # Drop NaN scores
        per_doc = per_doc.dropna(subset=["score"])
        y = per_doc["is_member"].astype(int).to_numpy()
        s = per_doc["score"].to_numpy()
        # Sort by score descending; sweep threshold.
        order = np.argsort(-s)
        ys = y[order]
        n_pos = int(ys.sum())
        n_neg = int(len(ys) - n_pos)
        if n_pos > 0 and n_neg > 0:
            tp = np.cumsum(ys)
            fp = np.cumsum(1 - ys)
            tpr = tp / n_pos
            fpr = fp / n_neg
            tpr = np.concatenate([[0.0], tpr])
            fpr = np.concatenate([[0.0], fpr])
        else:
            tpr = np.array([0.0, 1.0])
            fpr = np.array([0.0, 1.0])

        ax_roc.plot(fpr, tpr, color=OI["vermillion"], lw=1.8,
                     zorder=4, label="headline cell")
        ax_roc.plot([0, 1], [0, 1], color="grey",
                     linestyle=":", linewidth=0.8, zorder=1, label="chance")
        # Operating-point markers from headline.json.
        with open(Path(out_stem).parent.parent
                    / "p3_scores" / "headline.json") as f:
            hl = json.load(f)["headline"]
        ax_roc.scatter([0.01, 0.10],
                         [hl["tpr_at_fpr_001"], hl["tpr_at_fpr_01"]],
                         color=OI["vermillion"], s=35, zorder=6,
                         edgecolor="black", linewidth=0.8)
        ax_roc.text(0.012, hl["tpr_at_fpr_001"] + 0.025,
                     f"FPR=1%\nTPR={hl['tpr_at_fpr_001']:.3f}",
                     fontsize=7, ha="left", va="bottom")
        ax_roc.text(0.105, hl["tpr_at_fpr_01"] + 0.005,
                     f"FPR=10%\nTPR={hl['tpr_at_fpr_01']:.3f}",
                     fontsize=7, ha="left", va="bottom")
        ax_roc.set_xlabel("False positive rate")
        ax_roc.set_ylabel("True positive rate")
        ax_roc.set_xlim(0, 1)
        ax_roc.set_ylim(0, 1)
        ax_roc.set_title(
            f"(b) Headline ROC (AUC = {hl['auc']:.3f}, "
            f"n_m=n_nm=347)",
            fontsize=9.5, loc="left", pad=4,
        )
        ax_roc.grid(linestyle="--", alpha=0.3, zorder=0)
        ax_roc.legend(loc="lower right", fontsize=7.5)

    # Reserve space at the bottom for the footnote on the bar panel.
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    pdf_path = Path(out_stem).with_suffix(".pdf")
    png_path = Path(out_stem).with_suffix(".png")
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=200)
    plt.close(fig)

    return {
        "figure": "F1",
        "panels": ["bar_chart", "roc"] if have_roc else ["bar_chart"],
        "data_sources": [
            {"path": str(results_json),
             "filter": {
                 "domain": HEADLINE_DOMAIN, "signal": HEADLINE_SIGNAL,
                 "aggregator": HEADLINE_AGG,
             },
             "rows": bar_rows},
            *([{"path": str(headline_per_doc_parquet),
                "n_member_docs": int((per_doc["is_member"].astype(int) == 1).sum()),
                "n_nonmember_docs": int((per_doc["is_member"].astype(int) == 0).sum())}]
              if have_roc else []),
        ],
        "output": [str(pdf_path), str(png_path)],
    }


# ---------------------------------------------------------------------------
# F3 — Chunk vs document AUC
# ---------------------------------------------------------------------------


def render_f3(
    chunk_vs_doc_json: Path,
    out_stem: Path,
) -> dict:
    """F3: paired bars per signal showing chunk-level AUC vs. document-
    level AUC, headline reference (vg_minus_llama3)."""
    _setup_paper_style()

    cvd = pd.read_json(chunk_vs_doc_json)
    HEADLINE_REF = "vg_minus_llama3"
    SIGNALS = ["nll_mean", "min_k_pct_20", "min_k_pct_plus_20"]
    SIGNAL_LABELS = {
        "nll_mean": "nll_mean",
        "min_k_pct_20": "Min-K%",
        "min_k_pct_plus_20": "Min-K%++\n(headline)",
    }

    rows = []
    for sig in SIGNALS:
        m = cvd[(cvd.signal == sig) & (cvd.reference == HEADLINE_REF)]
        if len(m) != 1:
            continue
        m0 = m.iloc[0]
        # Use lr_test for doc-level since that's the headline aggregator.
        # Fall back to doc_mean if lr column missing.
        doc_auc = float(m0.get("doc_lr_auc", m0["doc_mean_auc"]))
        doc_ci_lo = float(m0.get("doc_lr_ci_lo", m0["doc_mean_ci_lo"]))
        doc_ci_hi = float(m0.get("doc_lr_ci_hi", m0["doc_mean_ci_hi"]))
        chunk_auc = float(m0["chunk_auc"])
        chunk_ci_lo = float(m0["chunk_ci_lo"])
        chunk_ci_hi = float(m0["chunk_ci_hi"])
        rows.append({
            "signal": sig, "label": SIGNAL_LABELS[sig],
            "chunk_auc": chunk_auc, "chunk_lo": chunk_ci_lo, "chunk_hi": chunk_ci_hi,
            "doc_auc": doc_auc, "doc_lo": doc_ci_lo, "doc_hi": doc_ci_hi,
            "delta": doc_auc - chunk_auc,
        })
    df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(4.8, 3.5))
    x = np.arange(len(df))
    width = 0.36
    bars_c = ax.bar(
        x - width / 2, df["chunk_auc"], width=width,
        color=OI["skyblue"], edgecolor="black", linewidth=0.7,
        label="chunk-level", zorder=3,
    )
    bars_d = ax.bar(
        x + width / 2, df["doc_auc"], width=width,
        color=OI["vermillion"], edgecolor="black", linewidth=0.7,
        label="document-level (lr_test)", zorder=3,
    )
    ax.errorbar(
        x - width / 2, df["chunk_auc"],
        yerr=[df["chunk_auc"] - df["chunk_lo"],
              df["chunk_hi"] - df["chunk_auc"]],
        fmt="none", ecolor="black", capsize=2, capthick=0.8, lw=0.8, zorder=4,
    )
    ax.errorbar(
        x + width / 2, df["doc_auc"],
        yerr=[df["doc_auc"] - df["doc_lo"],
              df["doc_hi"] - df["doc_auc"]],
        fmt="none", ecolor="black", capsize=2, capthick=0.8, lw=0.8, zorder=4,
    )
    ax.axhline(0.5, color="grey", linestyle=":", linewidth=0.8, zorder=1)
    # Delta annotation above each pair.
    for xi, row in zip(x, df.itertuples()):
        max_top = max(row.chunk_hi, row.doc_hi)
        ax.annotate(
            f"Δ = {row.delta:+.3f}",
            xy=(xi, max_top + 0.025), ha="center", va="bottom",
            fontsize=7.5, color=OI["green"], weight="bold", zorder=5,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(df["label"], fontsize=8)
    ax.set_ylabel("Doc-level MIA AUC")
    ax.set_ylim(0.40, 0.95)
    ax.set_title(
        "F3: chunk → doc AUC lift\n"
        f"(reference: {HEADLINE_REF})",
        loc="left", fontsize=9, pad=4,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.3, zorder=0)
    ax.legend(loc="lower left", fontsize=8, framealpha=0.92)

    fig.tight_layout()
    pdf_path = Path(out_stem).with_suffix(".pdf")
    png_path = Path(out_stem).with_suffix(".png")
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=200)
    plt.close(fig)

    return {
        "figure": "F3",
        "panels": ["paired_bars_per_signal"],
        "data_sources": [
            {"path": str(chunk_vs_doc_json),
             "filter": {"reference": HEADLINE_REF, "signals": SIGNALS},
             "rows": rows},
        ],
        "output": [str(pdf_path), str(png_path)],
    }
