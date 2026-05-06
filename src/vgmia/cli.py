"""Command-line interface for vgmia.

Each shell-out subcommand is a faithful shim over its underlying
``scripts/`` driver: identical flag names, identical semantics. The
CLI exists so users have a stable, discoverable entry point; it does
not translate or reinterpret the script's arguments.

If the script changes its argparse signature, the CLI must follow.
``tests/test_cli_integration.py`` enforces this with ``--help``-level
checks on every commit.

Subcommands map 1-1 to the five framework components in §7.1 of the
paper:

    vgmia build-corpus     -> scripts/p1_build_corpus.py
    vgmia extract-signals  -> scripts/p2_extract_signals.py
    vgmia audit            -> scripts/p3_score.py
    vgmia compute-bound    in-process (vgmia.bounds)
    vgmia calibrate        -> scripts/p5_canary_redesign_generate.py
"""
from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

import typer

from vgmia import __version__

app = typer.Typer(
    name="vgmia",
    help="Document-level membership inference audit for DP-pretrained LLMs.",
    no_args_is_help=True,
    add_completion=False,
)


REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SCRIPTS = REPO_ROOT / "scripts"


def _run_script(script: str, extra: list[str]) -> int:
    """Forward to a scripts/ driver under the project's Python."""
    target = SCRIPTS / script
    if not target.is_file():
        typer.echo(f"error: missing driver script {target}", err=True)
        raise typer.Exit(code=2)
    cmd = [sys.executable, str(target), *extra]
    typer.echo(f"running: {' '.join(shlex.quote(c) for c in cmd)}", err=True)
    return subprocess.run(cmd, check=False).returncode


# ---------------------------------------------------------------------------
# Subcommands — each is a faithful shim over its underlying script.
# ---------------------------------------------------------------------------


@app.command(
    "build-corpus",
    help=(
        "Build a date-cutoff-respecting member/non-member corpus. "
        "Forwards to scripts/p1_build_corpus.py. --config is repeatable; "
        "later values override earlier ones (last wins)."
    ),
)
def build_corpus(
    config: List[Path] = typer.Option(
        ..., "--config", "-c",
        help="YAML config; pass repeatedly to layer overrides (last wins).",
    ),
    out_dir: Path = typer.Option(
        Path("artifacts"), "--out-dir",
        help="Output directory; corpus lands at <out_dir>/p1_corpus/.",
    ),
    sources: str = typer.Option(
        "wiki,arxiv,github", "--sources",
        help="Comma-separated subset of sources to run.",
    ),
    log_level: str = typer.Option("INFO", "--log-level"),
) -> None:
    extra: list[str] = []
    for c in config:
        extra += ["--config", str(c)]
    extra += [
        "--out-dir", str(out_dir),
        "--sources", sources,
        "--log-level", log_level,
    ]
    raise typer.Exit(code=_run_script("p1_build_corpus.py", extra))


@app.command(
    "extract-signals",
    help=(
        "Run per-chunk MIA signals (NLL, Min-K%, Min-K%++, zlib). "
        "Forwards to scripts/p2_extract_signals.py. --model takes a "
        "registry key (vaultgemma | gemma2_2b), not a Hugging Face ID."
    ),
)
def extract_signals(
    model: str = typer.Option(
        ..., "--model",
        help="Model registry key: 'vaultgemma' or 'gemma2_2b'.",
    ),
    config: List[Path] = typer.Option(
        ..., "--config", "-c",
        help="YAML config; pass repeatedly to layer overrides (last wins).",
    ),
    corpus_dir: Path = typer.Option(
        Path("artifacts/p1_corpus"), "--corpus-dir",
        help="Path to the P1 corpus output (contains chunks.parquet).",
    ),
    out_dir: Path = typer.Option(
        Path("artifacts/p2_signals"), "--out-dir",
        help="Output directory for per-shard signal parquets.",
    ),
    batch_size: int = typer.Option(8, "--batch-size"),
    log_level: str = typer.Option("INFO", "--log-level"),
) -> None:
    extra: list[str] = ["--model", model]
    for c in config:
        extra += ["--config", str(c)]
    extra += [
        "--corpus-dir", str(corpus_dir),
        "--out-dir", str(out_dir),
        "--batch-size", str(batch_size),
        "--log-level", log_level,
    ]
    raise typer.Exit(code=_run_script("p2_extract_signals.py", extra))


@app.command(
    "audit",
    help=(
        "Score the audit's headline cell + robustness aggregators. "
        "Forwards to scripts/p3_score.py."
    ),
)
def audit(
    signals_dir: Path = typer.Option(
        Path("artifacts/p2_signals"), "--signals-dir",
        help="Directory of per-shard signal parquets from extract-signals.",
    ),
    corpus_dir: Path = typer.Option(
        Path("artifacts/p1_corpus"), "--corpus-dir",
        help="Path to the P1 corpus output.",
    ),
    out_dir: Path = typer.Option(
        Path("artifacts/p3_scores"), "--out-dir",
        help="Output directory for scoring results.",
    ),
    prereg: Path = typer.Option(
        Path("configs/preregister.yaml"), "--prereg",
        help="Pre-registration YAML (locks signal/reference/aggregator).",
    ),
    base_config: Path = typer.Option(
        Path("configs/base.yaml"), "--base-config",
        help="Base config YAML (chunk size, seeds, paths).",
    ),
    membership_tier: str = typer.Option(
        "B", "--membership-tier",
        help="Membership-label tier: B (date-cutoff split) or D (oracle).",
    ),
    tier_d_path: Optional[Path] = typer.Option(
        None, "--tier-d-path",
        help="Path to Tier-D oracle output (only used when --membership-tier D).",
    ),
) -> None:
    extra = [
        "--signals-dir", str(signals_dir),
        "--corpus-dir", str(corpus_dir),
        "--out-dir", str(out_dir),
        "--prereg", str(prereg),
        "--base-config", str(base_config),
        "--membership-tier", membership_tier,
    ]
    if tier_d_path is not None:
        extra += ["--tier-d-path", str(tier_d_path)]
    raise typer.Exit(code=_run_script("p3_score.py", extra))


@app.command(
    "compute-bound",
    help=(
        "Compute the linear-mu group-DP AUC bound at (sigma, k). "
        "Runs in-process; no GPU or torch needed."
    ),
)
def compute_bound(
    sigma: float = typer.Option(..., "--sigma", help="Released noise multiplier."),
    k: int = typer.Option(20, "--k", help="Chunks per document."),
    out: Optional[Path] = typer.Option(
        None, "--out", "-o", help="Optional bound-curve JSON output.",
    ),
) -> None:
    from vgmia.bounds import linear_mu_group_auc_bound

    eps_seq, mu, auc_bound = linear_mu_group_auc_bound(sigma=sigma, k=k)
    typer.echo(f"sigma           = {sigma}")
    typer.echo(f"per-seq eps     = {eps_seq:.6f}")
    typer.echo(f"per-seq mu      = {mu:.6f}")
    typer.echo(f"AUC bound (k={k}) = {auc_bound:.6f}")
    if out is not None:
        out.write_text(
            f'{{"sigma": {sigma}, "k": {k}, "eps_seq": {eps_seq}, '
            f'"mu": {mu}, "auc_bound": {auc_bound}}}\n'
        )


@app.command(
    "calibrate",
    help=(
        "Run a single-occurrence canary fine-tune for the audit-floor "
        "diagnostic. Forwards to scripts/p5_canary_redesign_generate.py."
    ),
)
def calibrate(
    n_canary: int = typer.Option(200, "--n-canary"),
    n_control: int = typer.Option(200, "--n-control"),
    n_distractor: int = typer.Option(100, "--n-distractor"),
    out_dir: Path = typer.Option(
        Path("artifacts/p5_canary_v2"), "--out-dir",
        help="Output directory for canary corpus + manifest.",
    ),
    p1_corpus: Path = typer.Option(
        Path("/ephemeral/vgmia/artifacts/p1_corpus"), "--p1-corpus",
        help="Path to the P1 corpus output to draw distractors from.",
    ),
    target_tokens: Optional[int] = typer.Option(None, "--target-tokens"),
    batch_size: int = typer.Option(8, "--batch-size"),
    quick: bool = typer.Option(False, "--quick"),
) -> None:
    extra = [
        "--n-canary", str(n_canary),
        "--n-control", str(n_control),
        "--n-distractor", str(n_distractor),
        "--out-dir", str(out_dir),
        "--p1-corpus", str(p1_corpus),
        "--batch-size", str(batch_size),
    ]
    if target_tokens is not None:
        extra += ["--target-tokens", str(target_tokens)]
    if quick:
        extra += ["--quick"]
    raise typer.Exit(code=_run_script("p5_canary_redesign_generate.py", extra))


@app.command("version")
def version() -> None:
    """Print the vgmia version."""
    typer.echo(__version__)


def main() -> None:
    """Entry point for the ``vgmia`` console script."""
    app()


if __name__ == "__main__":
    main()
