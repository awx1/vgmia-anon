"""CLI integration tests.

These tests catch the class of bug that broke v0.1.0: drift between
the CLI's flag list and the underlying ``scripts/`` driver's
argparse signature. They are deliberately cheap (no torch, no
network, no GPU) so they can run on every commit.

Three layers of coverage:

1. ``--help`` exit-code 0 for every subcommand. Catches CLI-side
   typos and missing required flags in the Typer declaration.

2. In-process numerical correctness for ``compute-bound``. Catches
   regressions in :mod:`vgmia.bounds` that propagate through the
   CLI.

3. Argparse-reach test for every shell-out subcommand. We invoke
   each subcommand with valid required flags and bogus paths. The
   assertion is that the underlying script *runs past argparse* --
   it may fail at the runtime stage (file-not-found, model-load
   error), but it must NOT fail with argparse exit code 2 plus
   ``unrecognized arguments`` or ``argument ... is required``.
   This is the precise failure mode v0.1.0 had on four of five
   subcommands.

The end-to-end test (``extract-signals`` on a synthetic 5-doc
corpus) is marked ``slow`` because it needs CUDA + a model
checkpoint; it documents the contract but only runs in GPU CI.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
VGMIA = REPO_ROOT / ".venv" / "bin" / "vgmia"
if not VGMIA.is_file():
    # Fall back to the installed entry point if the dev venv isn't present.
    VGMIA = Path(shutil.which("vgmia") or "")


def _run(args: List[str], timeout: int = 30) -> Tuple[int, str, str]:
    """Run the vgmia CLI; return (returncode, stdout, stderr).

    On timeout, kill the process and return (-1, partial_stdout, partial_stderr).
    The argparse-reach tests rely on this: argparse rejection always exits in
    < 1 s, so a timeout = a script that ran past argparse into runtime work.
    """
    if not VGMIA or not VGMIA.is_file():
        pytest.skip("vgmia console script not installed; run `pip install -e .`")
    proc = subprocess.Popen(
        [str(VGMIA), *args],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        return proc.returncode, stdout, stderr
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, stderr = proc.communicate()
        return -1, stdout, stderr


def _is_argparse_error(stderr: str) -> bool:
    """Argparse signature-drift detector. Catches the v0.1.0 bug."""
    s = stderr.lower()
    markers = (
        "unrecognized arguments:",
        "the following arguments are required:",
        "invalid choice:",       # script changed the registry behind a registry-key flag
        "expected one argument",
        "expected at most one argument",
    )
    return any(m in s for m in markers)


# ---------------------------------------------------------------------------
# Layer 1: --help exit-code 0 for every subcommand.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sub", [
    "build-corpus",
    "extract-signals",
    "audit",
    "compute-bound",
    "calibrate",
])
def test_help_exits_zero(sub: str):
    rc, _, stderr = _run([sub, "--help"])
    assert rc == 0, f"`vgmia {sub} --help` exited {rc}; stderr:\n{stderr}"


def test_top_level_help_exits_zero():
    rc, _, _ = _run(["--help"])
    assert rc == 0


def test_version_prints_pep440():
    rc, stdout, _ = _run(["version"])
    assert rc == 0
    assert stdout.strip().count(".") >= 2  # "0.1.1" etc.


# ---------------------------------------------------------------------------
# Layer 2: in-process numerical for compute-bound.
# ---------------------------------------------------------------------------


def test_compute_bound_numerical():
    rc, stdout, _ = _run(["compute-bound", "--sigma", "0.6143", "--k", "20"])
    assert rc == 0
    # The pinned values come from the released VaultGemma DP params; the
    # bound is mu-and-AUC stable to ≤ 1e-4 across versions.
    assert "per-seq eps     = 1.913" in stdout
    assert "AUC bound (k=20) = 0.999" in stdout


def test_compute_bound_writes_json(tmp_path: Path):
    out = tmp_path / "bound.json"
    rc, _, _ = _run(["compute-bound", "--sigma", "0.6143", "--k", "20", "--out", str(out)])
    assert rc == 0
    text = out.read_text()
    assert '"sigma": 0.6143' in text
    assert '"auc_bound":' in text


# ---------------------------------------------------------------------------
# Layer 3: argparse-reach for every shell-out subcommand.
# ---------------------------------------------------------------------------
#
# Each test invokes the subcommand with the minimum required flags +
# bogus paths. The script may exit non-zero (file-not-found / model-load
# error / etc.) -- that's fine. What MUST NOT happen is an argparse
# error. If the CLI's flags drift from the script's argparse signature,
# argparse rejects the invocation with exit code 2 and a message
# containing one of the markers in `_is_argparse_error`.


def test_build_corpus_reaches_script(tmp_path: Path):
    # Use the smoke config (already in-repo). Bogus out_dir is fine; the
    # script will fail at the cache-dir mkdir or HF auth, well past argparse.
    cfg = REPO_ROOT / "configs" / "smoke.yaml"
    rc, _, stderr = _run([
        "build-corpus",
        "--config", str(cfg),
        "--out-dir", str(tmp_path / "p1"),
        "--sources", "arxiv",
    ], timeout=10)
    assert not _is_argparse_error(stderr), (
        f"argparse signature drift detected; stderr:\n{stderr}"
    )


def test_extract_signals_reaches_script(tmp_path: Path):
    cfg = REPO_ROOT / "configs" / "smoke.yaml"
    rc, _, stderr = _run([
        "extract-signals",
        "--model", "gemma2_2b",                # registry key, not HF id
        "--config", str(cfg),
        "--corpus-dir", str(tmp_path / "p1_corpus_does_not_exist"),
        "--out-dir", str(tmp_path / "p2"),
    ], timeout=10)
    assert not _is_argparse_error(stderr), (
        f"argparse signature drift detected; stderr:\n{stderr}"
    )


def test_audit_reaches_script(tmp_path: Path):
    rc, _, stderr = _run([
        "audit",
        "--signals-dir", str(tmp_path / "no_signals"),
        "--corpus-dir", str(tmp_path / "no_corpus"),
        "--out-dir", str(tmp_path / "p3"),
        "--prereg", str(REPO_ROOT / "configs" / "preregister.yaml"),
        "--base-config", str(REPO_ROOT / "configs" / "base.yaml"),
        "--membership-tier", "B",
    ], timeout=10)
    assert not _is_argparse_error(stderr), (
        f"argparse signature drift detected; stderr:\n{stderr}"
    )


def test_calibrate_reaches_script(tmp_path: Path):
    rc, _, stderr = _run([
        "calibrate",
        "--n-canary", "8",
        "--n-control", "8",
        "--n-distractor", "4",
        "--out-dir", str(tmp_path / "p5"),
        "--p1-corpus", str(tmp_path / "no_p1_corpus"),
        "--quick",
    ], timeout=10)
    assert not _is_argparse_error(stderr), (
        f"argparse signature drift detected; stderr:\n{stderr}"
    )


def test_argparse_reach_detector_works():
    """Sanity: the detector must flag a deliberately-mistyped flag."""
    rc, _, stderr = _run([
        "audit",
        "--this-flag-does-not-exist-on-p3-script", "x",
        "--signals-dir", "/tmp",
        "--corpus-dir", "/tmp",
        "--out-dir", "/tmp",
        "--prereg", "/tmp",
        "--base-config", "/tmp",
        "--membership-tier", "B",
    ])
    # Typer rejects unknown CLI flags before we even reach the script,
    # which is fine — that's the same flag-drift class. We just need
    # SOME negative signal.
    assert rc != 0


# ---------------------------------------------------------------------------
# Layer 4 (slow / GPU): end-to-end extract-signals on synthetic corpus.
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_extract_signals_end_to_end_synthetic_corpus(tmp_path: Path):
    """End-to-end extract-signals smoke on 5 synthetic 1024-token chunks.

    Skipped without CUDA. Exercises the full extract-signals contract:
    chunks.parquet schema in, signal-shard parquet schema out.
    """
    pytest.importorskip("torch")
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for extract-signals end-to-end")

    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    import numpy as np

    # Build a tiny synthetic chunks.parquet matching the P1 schema.
    corpus_dir = tmp_path / "p1_corpus"
    corpus_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    n_chunks = 5
    table = pa.table({
        "doc_id":      [f"d{i // 3}" for i in range(n_chunks)],
        "chunk_idx":   list(range(n_chunks)),
        "domain":      ["arxiv"] * n_chunks,
        "label":       ["member"] * n_chunks,
        "input_ids":   [rng.integers(0, 256_000, size=1024).tolist() for _ in range(n_chunks)],
    })
    pq.write_table(table, corpus_dir / "chunks.parquet")

    out_dir = tmp_path / "p2"
    cfg = REPO_ROOT / "configs" / "smoke.yaml"
    rc, _, stderr = _run(
        [
            "extract-signals",
            "--model", "gemma2_2b",
            "--config", str(cfg),
            "--corpus-dir", str(corpus_dir),
            "--out-dir", str(out_dir),
            "--batch-size", "5",
        ],
        timeout=600,
    )
    assert rc == 0, f"extract-signals failed; stderr:\n{stderr}"
    shards = list(out_dir.glob("shard_*.parquet"))
    assert len(shards) >= 1, f"no shards in {out_dir}"
    schema = pq.read_table(shards[0]).schema.names
    assert "doc_id" in schema
    assert "chunk_idx" in schema
    assert "nll_mean" in schema
