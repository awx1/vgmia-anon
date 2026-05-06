# vgmia (anonymous companion repo)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)

**Document-level membership inference audit framework for differentially
private pretrained language models.**

This is the anonymized code companion for an under-review submission. It
contains the audit pipeline, reusable components, and the artifact
outputs that back the paper's headline claims; the paper PDF itself is
hosted separately by the conference.

`vgmia` audits whether a released DP-pretrained LLM leaks documents at the
*document* level, given that its DP guarantee is typically published *per
sequence*. It packages five reusable components (corpus build, signal
extraction, calibrated aggregation, group-DP bound, audit-sensitivity
calibration) into a release-time pipeline that produces three linked
artifacts auditors can attach to any DP-LLM release: a document-level
group-DP bound curve, a pre-registered empirical document-MIA audit, and
a signal-specific audit sensitivity band.

The framework is applied to Google's **VaultGemma-1B** (the first flagship
DP-pretrained release, ε = 2.0 per 1024-token sequence). On the
pre-registered headline cell (arxiv, Min-K%++ vs. cross-cutoff Llama-3,
calibrated LR-test): **AUC = 0.576 [0.534, 0.619]**, with TPR = 0.006 at
FPR = 1% on n_m = n_nm = 347 documents.

## Install

```bash
pip install -e .
```

For development:

```bash
pip install -e .[dev]
pytest tests/
```

## Quick start

```python
from vgmia.bounds import linear_mu_group_auc_bound, SIGMA_VG

# The accounting gap (no model needed; pure DP-accountant math).
eps_seq, mu, auc_bound = linear_mu_group_auc_bound(sigma=SIGMA_VG, k=20)
print(f"per-seq eps = {eps_seq:.3f}, AUC bound at k=20: {auc_bound:.3f}")
# per-seq eps = 1.913, AUC bound at k=20: 1.000  (under Phi(k*mu/sqrt(2)))
```

CLI:

```bash
vgmia compute-bound --sigma 0.6143 --k 20
vgmia build-corpus    --config configs/corpus_arxiv_headline.yaml --out-dir artifacts --sources arxiv
vgmia extract-signals --model vaultgemma --config configs/base.yaml \
                      --corpus-dir artifacts/p1_corpus --out-dir artifacts/p2_signals
vgmia audit           --signals-dir artifacts/p2_signals --corpus-dir artifacts/p1_corpus \
                      --out-dir artifacts/p3_scores \
                      --prereg configs/score_headline.yaml --base-config configs/base.yaml
vgmia calibrate       --p1-corpus artifacts/p1_corpus --out-dir artifacts/p5_canary_v3
```

End-to-end example for VaultGemma-1B: [`examples/vaultgemma_audit/`](examples/vaultgemma_audit/).

## Documentation

- [`docs/quickstart.md`](docs/quickstart.md) — 5-minute walkthrough on a
  toy corpus.
- [`docs/api.md`](docs/api.md) — module-by-module API reference.
- [`docs/audit_protocol.md`](docs/audit_protocol.md) — methodological
  contract: what's audited, what isn't, expected inputs/outputs.
- [`docs/extending.md`](docs/extending.md) — adding a new domain,
  signal, or reference model.

## Project layout

```
src/vgmia/        Library: corpus, signals, audit, bounds, calibrate, canary, cli
scripts/          Drivers for paper-result reproduction (p1..p7, d1)
configs/          YAML configs the drivers consume
artifacts/        Selected paper-facing outputs (figures, JSON/parquet
                  scoring grids, validator JSONs). Heavy intermediate
                  outputs (raw corpus, signal parquets, training logs)
                  are regenerable from the scripts.
docs/             User-facing documentation
examples/         Reproducibility examples
tests/            pytest suite (GPU tests skipped on CPU)
```

## What this framework does (and doesn't)

| | In scope | Out of scope |
|---|---|---|
| **Threat model** | log-probability-only adversary with public weights, document-level membership only | Verbatim extraction, prompt-engineered attacks, side-channel signals from training infra |
| **Audit signal** | NLL aggregations (mean, Min-K%, Min-K%++) + cross-cutoff reference subtraction + LR-test | Per-token analysis at canary positions, latent-representation probing |
| **Calibration** | Single-occurrence canary fine-tunes at chosen ε on k=1 canaries | High-occurrence (≥10×) regimes; per-canary fine-tunes; multi-chunk bands |
| **Bound** | Linear-μ group-DP AUC bound (Ganesh 2024 + Mahloujifar 2022) under Φ(kμ/√2) | Tighter group-DP forms; PRV-based group bounds |
| **Domains** | arxiv, github, c4, wiki (multi-domain via the same components) | Audio, image, structured-table corpora |

See [`docs/audit_protocol.md`](docs/audit_protocol.md) for the full
methodological contract.

## Reproducing the paper headline numbers

Without GPU access, the following can be re-derived locally from the
shipped artifacts:

- **Bound curve (Figure 1, Table 3).** `python scripts/d1_bound.py` and
  `python scripts/p3_5_sensitivity.py` re-compute the linear-μ
  group-DP bound and the critical-ε sensitivity table from the released
  VaultGemma DP parameters (no checkpoint needed).
- **Headline AUC (Table 1).** `artifacts/p3_scores/results.json` and
  `headline.json` contain the per-aggregator AUCs and bootstrap CIs for
  the pre-registered cell.
- **Audit sensitivity band (Table 2).** `artifacts/p5_canary_v4_highrep/`
  and `artifacts/p7_*` contain the validator JSONs and rescore outputs
  feeding the band.

GPU-bound steps (signal extraction on VaultGemma-1B; canary
fine-tunes) are documented in [`examples/vaultgemma_audit/`](examples/vaultgemma_audit/).

## License

MIT, see [LICENSE](LICENSE).
