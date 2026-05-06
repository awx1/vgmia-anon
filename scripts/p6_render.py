"""P6 render orchestrator — produces tier-1 figures + tables.

Tier-1 deliverables (this session):
  artifacts/p6_figures/f1_headline.{pdf,png}    — F1 (AUC bars + ROC)
  artifacts/p6_figures/f3_chunk_vs_doc.{pdf,png} — F3 (chunk vs doc)
  artifacts/p6_figures/t1_main_results.tex      — T1
  artifacts/p6_figures/provenance.json          — provenance map

Tier-2 (deferred):
  F5, F6, T2-T5.

The F1 ROC curve requires per-doc scores for the headline cell. Those
aren't persisted by `scripts/p3_score.py`, so this script reproduces
the headline scoring path via importlib (loads p3_score as a module
without running its CLI) and saves
`artifacts/p3_scores/headline_per_doc_scores.parquet` as a side-effect.
The reproduction matches the numbers in `artifacts/p3_scores/headline.json`
exactly (same seed, same 30/70 split, same LRCalibrator).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def _import_p3_score():
    """Load scripts/p3_score.py as a module without running its CLI."""
    spec = importlib.util.spec_from_file_location(
        "p3_score_module", ROOT / "scripts" / "p3_score.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["p3_score_module"] = mod
    spec.loader.exec_module(mod)
    return mod


def reproduce_headline_per_doc_scores(
    signals_dir: Path,
    corpus_dir: Path,
    out_parquet: Path,
    calibration_frac: float = 0.3,
    seed: int = 1337,
) -> Path:
    """Reproduce the headline cell's per-doc lr_test scores by re-
    invoking the same code path as `scripts/p3_score.py`. Saves the
    resulting (doc_id, score, is_member) frame for use in F1's ROC."""
    p3 = _import_p3_score()

    print(f"[p6] loading P2 signals from {signals_dir}…")
    chunks = p3.load_signals(signals_dir)
    chunks = p3.attach_doc_meta(chunks, corpus_dir)
    chunks = chunks[chunks["source"] == "arxiv"].copy()
    print(f"[p6]   arxiv chunks: {len(chunks)} ({chunks.is_member.sum()} member)")

    # Compute the headline cell value column: vg_min_k_pct_plus_20 −
    # llama3_min_k_pct_plus_20.
    val = p3.chunk_value(chunks, "min_k_pct_plus_20", "vg_minus_llama3")
    if val is None:
        raise SystemExit("headline value column unavailable; check P2 signals + P3.0")
    chunks = chunks.assign(value=val)

    # Calibration / eval split (same seed, same stratification).
    split = p3.make_eval_split(chunks, calibration_frac, seed)
    chunks = chunks.merge(split, on="doc_id", how="inner")
    chunks_calib = chunks[chunks["eval_split"] == "calibration"]
    chunks_eval = chunks[chunks["eval_split"] == "eval"]

    print(f"[p6]   calib chunks: {len(chunks_calib)}; eval chunks: {len(chunks_eval)}")

    doc_df, _per_chunk, diags = p3.doc_scores_lr(
        chunks_calib, chunks_eval, value_col="value",
    )
    print(f"[p6]   per-doc scores: {len(doc_df)} rows; "
          f"{doc_df.is_member.sum()} member, "
          f"{(~doc_df.is_member).sum()} non-member")
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    doc_df.to_parquet(out_parquet, index=False)
    print(f"[p6]   wrote {out_parquet}")
    return out_parquet


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-json", type=Path,
                    default=ROOT / "artifacts/p3_scores/results.json")
    ap.add_argument("--headline-json", type=Path,
                    default=ROOT / "artifacts/p3_scores/headline.json")
    ap.add_argument("--chunk-vs-doc-json", type=Path,
                    default=ROOT / "artifacts/p3_scores/chunk_vs_doc.json")
    ap.add_argument("--signals-dir", type=Path,
                    default=ROOT / "artifacts/p2_signals")
    ap.add_argument("--corpus-dir", type=Path,
                    default=ROOT / "artifacts/p1_corpus")
    ap.add_argument("--out-dir", type=Path,
                    default=ROOT / "artifacts/p6_figures")
    ap.add_argument("--per-doc-parquet", type=Path,
                    default=ROOT / "artifacts/p3_scores/headline_per_doc_scores.parquet")
    ap.add_argument("--skip-roc", action="store_true",
                    help="Skip per-doc score reproduction; F1 will be bar chart only.")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Reproduce per-doc headline scores for the F1 ROC.
    have_per_doc = False
    if not args.skip_roc:
        if not args.signals_dir.exists() or not args.corpus_dir.exists():
            print(f"[p6] WARNING: signals dir or corpus dir missing — F1 ROC will be skipped.")
        else:
            try:
                reproduce_headline_per_doc_scores(
                    args.signals_dir, args.corpus_dir, args.per_doc_parquet,
                )
                have_per_doc = True
            except Exception as e:
                print(f"[p6] WARNING: headline per-doc reproduction failed: {e}")
                print(f"[p6]          F1 will fall back to bar-chart-only.")

    # Lazy import to allow --skip-roc on environments without matplotlib.
    from vgmia.figures import render_f1, render_f3
    from vgmia.tables import render_t1

    provenance: dict = {
        "generated_at": "2026-05-01",
        "renderer": str(Path(__file__).relative_to(ROOT)),
        "deliverables": [],
    }

    f1_prov = render_f1(
        results_json=args.results_json,
        out_stem=args.out_dir / "f1_headline",
        headline_per_doc_parquet=(args.per_doc_parquet if have_per_doc else None),
    )
    provenance["deliverables"].append(f1_prov)

    f3_prov = render_f3(
        chunk_vs_doc_json=args.chunk_vs_doc_json,
        out_stem=args.out_dir / "f3_chunk_vs_doc",
    )
    provenance["deliverables"].append(f3_prov)

    t1_prov = render_t1(
        results_json=args.results_json,
        headline_json=args.headline_json,
        out_path=args.out_dir / "t1_main_results.tex",
    )
    provenance["deliverables"].append(t1_prov)

    prov_path = args.out_dir / "provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2, default=str))
    print(f"[p6] wrote {prov_path}")

    print("\n[p6] tier-1 outputs:")
    for d in provenance["deliverables"]:
        for p in d["output"]:
            print(f"   {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
