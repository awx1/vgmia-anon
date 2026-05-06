"""Re-evaluate the P1 sanity gate against an existing manifest.

Used when only the gate thresholds change (e.g. introducing per-domain
ks_max). Loads <out_dir>/p1_corpus/manifest.json, re-checks per-domain KS
against the configured thresholds, and rewrites the manifest in place
with updated `ok`, `ks_max`, `sanity_ok`, and `sanity_failures` fields.

Does NOT touch documents.parquet or chunks.parquet — that data is still
the canonical corpus output.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml


def _deep_merge(base: Any, overlay: Any) -> Any:
    if isinstance(base, dict) and isinstance(overlay, dict):
        out = dict(base)
        for k, v in overlay.items():
            out[k] = _deep_merge(base.get(k), v) if k in base else v
        return out
    return overlay if overlay is not None else base


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, action="append")
    ap.add_argument("--out-dir", default="artifacts")
    args = ap.parse_args()

    cfg: dict[str, Any] = {}
    for p in args.config:
        with open(p) as f:
            cfg = _deep_merge(cfg, yaml.safe_load(f))
    p1 = cfg["p1_corpus"]

    ks_global = p1["ks_max"]
    ks_per = {src: dc["ks_max"] for src, dc in p1["domains"].items() if "ks_max" in dc}

    manifest_path = Path(args.out_dir) / "p1_corpus" / "manifest.json"
    with manifest_path.open() as f:
        manifest = json.load(f)

    fails: list[str] = []
    for src, rep in manifest["ks_report"].items():
        ks_max = ks_per.get(src, ks_global)
        rep["ks_max"] = ks_max
        rep["ok"] = rep["ks_post"] < ks_max
        if not rep["ok"]:
            fails.append(
                f"{src}: post-balance KS {rep['ks_post']:.3f} >= ks_max {ks_max}"
            )

    manifest["sanity_failures"] = fails
    manifest["sanity_ok"] = not fails
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))

    print(json.dumps({
        "manifest": str(manifest_path),
        "sanity_ok": manifest["sanity_ok"],
        "sanity_failures": fails,
        "ks_thresholds_applied": {**{k: ks_global for k in manifest["ks_report"]}, **ks_per},
    }, indent=2))


if __name__ == "__main__":
    main()
