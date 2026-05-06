"""P2 budget estimator. Reads chunks.parquet and prints disk + GPU
estimates so we don't kick off a multi-hour run that overruns the box.

Usage:
    python scripts/p2_estimate.py --corpus-dir artifacts/p1_corpus
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus-dir", default="artifacts/p1_corpus")
    ap.add_argument("--chunk-tokens", type=int, default=1024)
    ap.add_argument(
        "--throughput-target", type=float, default=80.0,
        help="A100/bf16/bs16 baseline chunks/sec for the 1B target model",
    )
    args = ap.parse_args()

    chunks = pq.read_metadata(Path(args.corpus_dir) / "chunks.parquet").num_rows
    t = args.chunk_tokens

    # Per-chunk fp16 NLL vector storage: (T-1) tokens × 2 bytes
    bytes_per_chunk_nll = (t - 1) * 2
    nll_total_mb = chunks * bytes_per_chunk_nll / 2**20

    # Scalar signals: ~6 floats per chunk, ~50 bytes per parquet row
    scalar_bytes = chunks * 60
    scalar_mb = scalar_bytes / 2**20

    # GPU time
    sec_target = chunks / args.throughput_target
    sec_oracle = chunks / args.throughput_target * 2.6  # Gemma-2-2B is 2.6x bigger

    summary = {
        "chunks": chunks,
        "chunk_tokens": t,
        "vaultgemma": {
            "scalar_signals_mb": round(scalar_mb, 2),
            "nll_tokens_mb": round(nll_total_mb, 2),
            "estimated_seconds_at_target_throughput": round(sec_target, 1),
        },
        "gemma2_2b": {
            "scalar_signals_mb": round(scalar_mb, 2),
            "nll_tokens_mb": 0.0,           # ref mode, not stored
            "estimated_seconds_at_2_6x": round(sec_oracle, 1),
        },
        "total_disk_mb": round(2 * scalar_mb + nll_total_mb, 2),
        "total_gpu_minutes": round((sec_target + sec_oracle) / 60, 1),
        "spec_disk_cap_gb": 50.0,
        "advice": (
            "OK — well under the 50 GB cap"
            if nll_total_mb / 1024 < 50.0
            else "EXCEEDS 50 GB cap — switch to per-position bins (32×32)"
        ),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
