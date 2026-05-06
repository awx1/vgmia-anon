"""Quick parquet inspector — shapes, dtypes, row samples, length histogram.

Used to spot-check P1 outputs without firing up a notebook.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--rows", type=int, default=3, help="rows to sample")
    args = ap.parse_args()

    path = Path(args.path)
    table = pq.read_table(path)
    schema = table.schema
    print(f"file: {path}")
    print(f"rows: {table.num_rows}  cols: {len(schema)}  size_bytes: {path.stat().st_size}")
    print("schema:")
    for f in schema:
        print(f"  {f.name}: {f.type}")

    print(f"\nfirst {args.rows} rows:")
    df = table.slice(0, args.rows).to_pandas()
    for i, row in df.iterrows():
        print(f"--- row {i} ---")
        for col in df.columns:
            v = row[col]
            if isinstance(v, str) and len(v) > 200:
                v = v[:200] + f"... [{len(row[col])} chars total]"
            elif hasattr(v, "__len__") and not isinstance(v, str):
                v = f"<{type(v).__name__} of length {len(v)}>"
            print(f"  {col}: {v}")

    # Length-style summary if there's an n_tokens column.
    if "n_tokens" in df.columns:
        full = table.column("n_tokens").to_pylist()
        if full:
            print(f"\nn_tokens: n={len(full)} min={min(full)} "
                  f"max={max(full)} mean={sum(full)/len(full):.0f}")

    if "split" in df.columns:
        from collections import Counter
        c = Counter(table.column("split").to_pylist())
        print(f"split counts: {dict(c)}")
    if "source" in df.columns:
        from collections import Counter
        c = Counter(table.column("source").to_pylist())
        print(f"source counts: {dict(c)}")


if __name__ == "__main__":
    main()
