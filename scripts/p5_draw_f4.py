"""F4 — pillar 3 figure: audit floor + bound + empirical, characterizing
the epistemic uncertainty in document-level MIA on VaultGemma.

Layout:
  X-axis: k (chunks per document, log scale).
  Y-axis: AUC, [0.40, 1.05].

Three layers:
  (a) Linear-μ group-DP **bound** (Mahloujifar/Ganesh) as a thick line
      vs k. Saturates at ≥0.99 by k≈15.
      Source: artifacts/option1/bound_curve.parquet (column auc_bound).
  (b) **Audit floor** band: horizontal shaded region [0.50, 0.60]
      across all k. The four calibration anchoring points (v1, v2_eps8,
      v2_eps64, v3) plotted at the canary's effective k = 1
      (whole-doc canaries are 1024 tokens = 1 chunk) with a small
      horizontal jitter for legibility, and bootstrap 95% CI bars.
  (c) **Empirical headline**: AUC = 0.576 [0.534, 0.619] as a
      horizontal red line + shaded CI band, drawn at the typical
      doc length k = 20 (the empirical corpus's median chunks-per-doc).

Annotation: arrow showing the gap between floor (~0.60) and bound
(~0.99) at k=20, labelled "epistemic uncertainty".

Outputs:
  artifacts/p5_calibration/figure_eps_calibration.pdf
  artifacts/p5_calibration/figure_eps_calibration.png

Pillar 3's substantive contribution per
`reports/p5_calibration_findings.md`: the floor and the bound bracket
an epistemic uncertainty the empirical measurement alone cannot
resolve.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Calibration anchoring points — (short_id, full_label, k_jitter, AUC, ci_lo, ci_hi).
# All canaries are 1024 tokens = 1 chunk → effective k=1; light jitter (each
# point < 10% from k=1) for legibility ONLY. The figure caption documents this.
CALIBRATION_POINTS = [
    # short, full_label, k, auc, ci_lo, ci_hi
    ("v1", "v1: arxiv + sparse fingerprints (ε=8)", 0.92, 0.5351, 0.5351 - 0.05, 0.5351 + 0.05),
    ("v2a", "v2a: LM whole-doc canaries (ε=8)", 0.97, 0.5061, 0.5061 - 0.057, 0.5061 + 0.057),
    ("v2b", "v2b: LM whole-doc canaries (ε=64)", 1.03, 0.5240, 0.5240 - 0.057, 0.5240 + 0.058),
    ("v3", "v3: 32-tok unique secret + 3× rep (ε=8)", 1.08, 0.5188, 0.4048, 0.6360),
]
# v3 multi-signal rescore (Run 1 health check): doc-mean NLL on the same
# checkpoint as the v3 validator point but tokenized from text rather than
# stored token_ids. Reported as a separate marker on the same x-stack.
V3_RESCORE_K = 1.13
V3_RESCORE_NLL_MEAN = 0.6024  # AUC point estimate
V3_RESCORE_CI_LO = 0.487
V3_RESCORE_CI_HI = 0.714

# Empirical headline (pillar 1).
EMPIRICAL_AUC = 0.576
EMPIRICAL_CI_LO = 0.534
EMPIRICAL_CI_HI = 0.619
EMPIRICAL_K_TYPICAL = 20  # median chunks-per-doc on the headline corpus

# Audit floor band (lower from v2_eps8=0.506, upper from v3 rescore=0.602).
FLOOR_LO = 0.50
FLOOR_HI = 0.60

# Bound at k=20 — the user-requested annotation point.
BOUND_K_ANNOTATE = 20


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bound-parquet", type=Path,
                    default=Path("artifacts/option1/bound_curve.parquet"))
    ap.add_argument("--out-stem", type=Path,
                    default=Path("artifacts/p5_calibration/figure_eps_calibration"))
    args = ap.parse_args()

    bound = pd.read_parquet(args.bound_parquet)
    args.out_stem.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    # (a) Bound curve.
    bk = bound["k"].to_numpy()
    bauc = bound["auc_bound"].to_numpy()
    ax.plot(bk, bauc, color="#1f3b8a", linewidth=2.2,
            label="Linear-μ bound (Mahloujifar / Ganesh)", zorder=4)
    bound_at_k = float(bound.loc[bound.k == BOUND_K_ANNOTATE, "auc_bound"].iloc[0])
    ax.scatter([BOUND_K_ANNOTATE], [bound_at_k],
               color="#1f3b8a", s=70, zorder=5)
    ax.text(BOUND_K_ANNOTATE, bound_at_k + 0.022,
             "k=20 (typical doc)",
             fontsize=8, color="#1f3b8a", ha="center", va="bottom",
             style="italic")

    # (b) Audit floor band — horizontal shaded region across all k.
    ax.axhspan(FLOOR_LO, FLOOR_HI, color="#e8a04a", alpha=0.22,
                zorder=1, label=f"Audit floor [{FLOOR_LO:.2f}, {FLOOR_HI:.2f}]")
    # Calibration anchoring points: tight horizontal jitter at k≈1.
    # No inline labels — they overlap at this scale; the lower-right
    # legend table disambiguates by color/shape.
    cal_label = "Calibration anchors (validator AUC, n=50–200)"
    for i, (short_id, full_label, k, auc, lo, hi) in enumerate(CALIBRATION_POINTS):
        ax.errorbar([k], [auc],
                     yerr=[[auc - lo], [hi - auc]],
                     fmt="o", color="#7a3e0a", markersize=8,
                     ecolor="#7a3e0a", capsize=3, capthick=1.2,
                     zorder=6, alpha=0.95,
                     label=cal_label if i == 0 else None)
    # v3 rescore: open-circle marker at the same k=1 stack, distinct shape.
    ax.errorbar([V3_RESCORE_K], [V3_RESCORE_NLL_MEAN],
                 yerr=[[V3_RESCORE_NLL_MEAN - V3_RESCORE_CI_LO],
                       [V3_RESCORE_CI_HI - V3_RESCORE_NLL_MEAN]],
                 fmt="o", markerfacecolor="white",
                 markeredgecolor="#7a3e0a", markeredgewidth=1.4,
                 markersize=10, ecolor="#7a3e0a", capsize=3, capthick=1.2,
                 zorder=7, alpha=0.95,
                 label="v3 rescored w/ nll_mean (open marker)")

    # (c) Empirical headline.
    ax.axhspan(EMPIRICAL_CI_LO, EMPIRICAL_CI_HI, color="#c0392b", alpha=0.18,
                zorder=2, label=f"Empirical headline 0.576 [{EMPIRICAL_CI_LO:.3f}, {EMPIRICAL_CI_HI:.3f}]")
    ax.axhline(EMPIRICAL_AUC, color="#c0392b", linewidth=1.6,
                linestyle="--", zorder=3)
    ax.scatter([EMPIRICAL_K_TYPICAL], [EMPIRICAL_AUC],
                color="#c0392b", marker="*", s=160, zorder=8,
                edgecolor="#7a1a0a", linewidth=0.7)
    ax.annotate("VaultGemma\nempirical headline\n(typical k≈20)",
                  xy=(EMPIRICAL_K_TYPICAL, EMPIRICAL_AUC),
                  xytext=(EMPIRICAL_K_TYPICAL * 2.4, EMPIRICAL_AUC - 0.10),
                  fontsize=8.5, color="#7a1a0a", ha="left",
                  arrowprops=dict(arrowstyle="-", color="#7a1a0a",
                                    lw=0.7, alpha=0.7))

    # Epistemic uncertainty annotation: anchored to the EMPIRICAL value
    # at k=20 (bottom) and the BOUND value at k=20 (top). The two endpoints
    # together with the bracket character ("<->") tell the reader: "what
    # we measure (empirical 0.576) and what's permitted (bound 0.999) are
    # this far apart, and the framework cannot resolve where in this
    # interval the model actually lives."
    delta_uncertainty = bound_at_k - EMPIRICAL_AUC
    ax.annotate(
        "",
        xy=(BOUND_K_ANNOTATE, bound_at_k - 0.005),
        xytext=(BOUND_K_ANNOTATE, EMPIRICAL_AUC + 0.005),
        arrowprops=dict(arrowstyle="<->", color="#444", lw=1.4),
    )
    ax.text(
        BOUND_K_ANNOTATE * 1.18,
        (EMPIRICAL_AUC + bound_at_k) / 2,
        f"epistemic\nuncertainty\n(~{delta_uncertainty:.2f} AUC)",
        fontsize=9, ha="left", va="center",
        color="#222",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                   edgecolor="#666", alpha=0.85),
    )

    ax.set_xscale("log")
    ax.set_xlim(0.7, 250)
    ax.set_ylim(0.40, 1.05)
    ax.set_xlabel("k (chunks per document)")
    ax.set_ylabel("Doc-level MIA AUC")
    ax.set_title(
        "Pillar 3: Audit sensitivity band and group-DP bound bracket\n"
        "the epistemic uncertainty in VaultGemma's doc-level MIA",
        fontsize=11,
    )
    ax.grid(True, which="both", linestyle="--", alpha=0.25)

    # Legend: top-left, where the bound curve has not yet risen and the
    # space is empty.
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="upper left", fontsize=8.5,
               framealpha=0.92)

    # Calibration-point key as a table in the lower-right corner. AUCs
    # listed so reader can map points to runs without inline labels.
    cal_lines = [
        f"v1   AUC=0.535  arxiv + sparse fingerprints (ε=8)",
        f"v2a  AUC=0.506  LM whole-doc canaries (ε=8)",
        f"v2b  AUC=0.524  LM whole-doc canaries (ε=64)",
        f"v3   AUC=0.519  32-tok unique secret + 3× rep (ε=8)",
        f"v3*  AUC=0.602  v3 rescored with nll_mean (open marker)",
    ]
    ax.text(0.99, 0.02,
             "Calibration anchors (in stack order, k=1 ± jitter):\n"
             + "\n".join(cal_lines),
             transform=ax.transAxes, fontsize=7.4, family="monospace",
             verticalalignment="bottom", horizontalalignment="right",
             color="#3a1f04",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#fdf6ec",
                       edgecolor="#7a3e0a", alpha=0.92))

    # Footnote captions documenting the two visual conventions the user
    # flagged: (1) the calibration anchors all share k=1 with light
    # horizontal jitter for legibility, and (2) the audit floor is
    # measured AT k=1 only — its horizontal extent is a visual reference
    # for comparison with the bound and the empirical at higher k, not
    # an empirical claim that the floor extends to all k.
    fig.text(
        0.5, 0.005,
        "Calibration anchors: horizontal spread for legibility only; all four (and v3*) are single-doc (k=1) "
        "membership measurements.\n"
        "Audit floor: measured at k=1; shown horizontally as a reference for comparison "
        "with bound and empirical at higher k.",
        ha="center", va="bottom", fontsize=7.5, style="italic",
        color="#444",
    )

    # Reserve space at the bottom for the footnote captions.
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    pdf_path = args.out_stem.with_suffix(".pdf")
    png_path = args.out_stem.with_suffix(".png")
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=160)
    print(f"[F4] wrote {pdf_path}")
    print(f"[F4] wrote {png_path}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
