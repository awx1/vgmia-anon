# Changelog

All notable changes to vgmia are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning
follows [SemVer](https://semver.org/spec/v2.0.0.html).

## [0.1.1] — 2026-05-01

Fix CLI subcommand flags to match underlying scripts (`build-corpus`,
`extract-signals`, `audit`, `calibrate`). v0.1.0 CLI was untested
against the scripts and is broken for shell-out subcommands; v0.1.1
fixes. Adds `tests/test_cli_integration.py` to catch this class of
bug on every commit (--help exit-code, in-process compute-bound
correctness, argparse-reach for each shell-out subcommand). Docs and
example updated to the patched flag set.

## [0.1.0] — 2026-05-01

Initial release. Audits VaultGemma-1B at the document level under a
pre-registered headline cell (arxiv / Min-K%++ / vg − Llama-3 /
`lr_test`) with AUC = 0.576 [0.534, 0.619] on n_m = n_nm = 347
documents. Companion paper: NeurIPS 2026 D&B submission.

### Added

- **Public API** at `vgmia.{corpus, signals, audit, bounds, calibrate}`,
  documented in `docs/api.md`.
- **`vgmia.audit`** module exposing `score_document`, `headline_cell`,
  `AuditReport`. The four robustness aggregators
  (`mean`, `trimmed_mean`, `geometric_mean`, `lr_test`) are user-facing.
- **CLI** (`vgmia` console script, Typer-based) with subcommands
  `build-corpus`, `extract-signals`, `audit`, `compute-bound`,
  `calibrate`. Each is a thin shim over the corresponding driver in
  `scripts/`.
- **Group-DP bound** (`vgmia.bounds.linear_mu_group_auc_bound`) implementing
  the Ganesh 2024 linear-μ form composed with the Mahloujifar et al. 2022
  *f*-DP-to-MI AUC conversion. Critical-ε sensitivity is in
  `scripts/d1_bound.py`.
- **KDE LR-test calibrator** (`vgmia.calibrate.LRCalibrator`).
- **Per-chunk MIA signals** (`vgmia.signals`): `nll_mean`,
  `min_k_pct`, `min_k_pct_plus`, `zlib_compression_ratio`.
- **Corpus builders** for arxiv, github, c4, wiki under `vgmia.corpus`.
- **Audit-floor diagnostic** scaffolding under `vgmia.canary` plus the
  P5 calibration drivers in `scripts/`.
- **Docs**: `docs/quickstart.md`, `docs/api.md`,
  `docs/audit_protocol.md`, `docs/extending.md`.
- **Reproducibility example** at `examples/vaultgemma_audit/`.
- **Project metadata**: `LICENSE` (MIT), `CITATION.cff`,
  PyPI-ready classifiers in `pyproject.toml`.

### Methodology lock

- Headline cell pre-registration locked at git SHA `1b6d398`
  ("P1: dedupe + rebalance + per-domain ks_max", 2026-04-28), prior
  to inspection of evaluation data.
- All post-lock commits are reproductions, robustness checks, or
  cosmetic; no post-lock commit modifies the headline cell's signal,
  reference, or aggregator.

### Known gaps (deferred to v0.2)

- Multi-domain headline cell (current headline is arxiv-only;
  github and c4 ship as secondary cells).
- Reference-model sensitivity table (T4) and per-domain plot (F6)
  are described in Appendix B-C but not yet rendered as artifacts.
- Real `examples/vaultgemma_audit/` end-to-end run (the v0.1 release
  ships the config + reproducibility manifest; the actual run requires
  GPU access to a checkpoint and a configured arxiv mirror).
- Docs are written as Markdown; mkdocs / sphinx site generation is
  not yet wired up.

