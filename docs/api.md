# API reference

Top-level imports:

```python
from vgmia import audit, bounds, calibrate, corpus, signals
```

The CLI mirrors these one-to-one (`vgmia <subcommand>`).

---

## `vgmia.corpus`

Build date-cutoff-respecting member/non-member corpora from public
sources.

| Symbol | Purpose |
|---|---|
| `corpus.arxiv.fetch_members(...)` | Pull pre-cutoff arxiv papers; emit chunked text + metadata. |
| `corpus.arxiv.fetch_nonmembers(...)` | Pull post-cutoff arxiv papers. |
| `corpus.github.fetch_members(...)` | GitHub READMEs at chosen cutoff. |
| `corpus.github.fetch_nonmembers(...)` | Post-cutoff GitHub READMEs. |
| `corpus.wiki.*` | Wikipedia revisions at cutoff. |
| `corpus.dates.parse_iso(...)`, `to_iso(...)`, `in_buffer(...)` | Date-range helpers used by every domain. |
| `corpus.filter.length_filter`, `ks_statistic`, `balance_by_length` | Length-distribution matching between member and non-member splits. |
| `corpus.tokenize.get_vault_tokenizer()`, `encode_full(...)` | VaultGemma tokenizer for chunking; matches the corpus the bound assumes. |

The `scripts/p1_build_corpus.py` driver consumes a YAML config and
produces `chunks.parquet`, `manifest.json`, and a per-domain split
report.

---

## `vgmia.signals`

Per-chunk MIA signals. Each function takes `(input_ids, logits)` (shape
conventions in the docstring) and returns either a scalar per chunk or
a per-token vector.

| Symbol | Returns | Notes |
|---|---|---|
| `signals.per_token_nll(input_ids, logits)` | float32 `[B, T-1]` | Building block; positions 1..T-1 of input_ids predicted from logits 0..T-2. |
| `signals.nll_mean(per_tok)` | scalar | Doc-mean NLL signal. |
| `signals.nll_token_fp16(per_tok)` | float16 vector | Per-token NLL stored at fp16 for downstream Min-K%. |
| `signals.min_k_pct(per_tok, k=0.20)` | scalar | Shi 2024 Min-K% — mean of top-k% highest-NLL tokens. |
| `signals.min_k_pct_plus(per_tok, vocab_logits, k=0.20)` | scalar | Zhang 2024 Min-K%++ (vocab-normalized). |
| `signals.zlib_compression_ratio(text)` | scalar | Carlini 2021 zlib baseline. |
| `signals.zlib_ratio(nll_mean_value, text)` | scalar | NLL/zlib composite (Carlini 2021). |

Sign convention: NLL values are positive (− log p). Higher NLL is
*non-member*-like. Min-K%++ scores are signed log-prob; lower
(more negative) means more surprising. The audit's
`vgmia.audit.score_document` treats both directions consistently via
the LR-test sign-agnostic aggregator.

---

## `vgmia.audit`

Document-level scoring + headline reporting.

### `score_document(chunk_signals, aggregator="lr_test", calibrator=None) -> float`

Aggregate a 1-D array of per-chunk signal values into a single
document-level score. `aggregator` is one of
`("mean", "trimmed_mean", "geometric_mean", "lr_test")`. `lr_test`
requires a fitted `LRCalibrator`.

### `headline_cell(member_doc_signals, nonmember_doc_signals, *, aggregator="lr_test", calibrator=None, signal=..., reference=..., n_bootstrap=10_000, seed=1337) -> AuditReport`

Score an entire (member, non-member) eval split end-to-end. Returns:

### `AuditReport` (dataclass)

```python
@dataclass(frozen=True)
class AuditReport:
    auc: float
    auc_ci_lo: float
    auc_ci_hi: float
    tpr_at_fpr_1: float
    tpr_at_fpr_10: float
    n_member: int
    n_nonmember: int
    aggregator: str
    signal: str
    reference: str
    n_bootstrap: int
```

Convertible to a dict via `.to_dict()`.

### Constants

- `audit.ALL_AGGREGATOR_NAMES` — the four aggregator names. Stable
  across releases.
- `audit.NON_LR_AGGREGATORS` — `dict[str, callable]` for the three
  non-LR aggregators.

---

## `vgmia.bounds`

Group-DP AUC bound under DP-SGD with sampling.

### `linear_mu_group_auc_bound(sigma, k, n=..., batch=..., t=..., target_delta=...) -> (eps_seq, mu_seq, auc_bound_k)`

Linear-μ group-DP composition (Ganesh 2024) plus *f*-DP-to-MI AUC
conversion (Mahloujifar 2022). Defaults match the VaultGemma release;
override `n`, `batch`, `t`, `target_delta` for other releases.

### `gdp_mu_from_eps_delta(eps, delta) -> mu`

Convert `(eps, delta)` into the Gaussian-DP μ via the f-DP characterization.

### `auc_bound_from_mu(mu) -> auc_bound`

Φ(μ / 2) — the AUC-on-attack-advantage bound for a μ-GDP mechanism.

### Pinned constants

```python
SIGMA_VG          = 0.6143481           # VaultGemma noise multiplier
ITERATIONS        = 100_000
BATCH_SIZE        = 506
BASE_DATASET_TOKENS = 13e12
MAX_DOC_REPETITION = 7
SEQ_LEN           = 1024
TARGET_DELTA      = 1.1e-10
SAMPLING_RATE     = BATCH_SIZE / TOTAL_SEQUENCES
```

Override these by passing the equivalent kwargs to the bound function.

---

## `vgmia.calibrate`

### `LRCalibrator(member, nonmember, clip=50.0)`

Fits two 1-D Gaussian KDEs on a held-out calibration split.

```python
cal = LRCalibrator(
    member    = chunk_signals_for_known_members,
    nonmember = chunk_signals_for_known_nonmembers,
)
log_lrs = cal.per_chunk_log_lr(chunk_signals)
```

The LR sign is correct by construction — higher → more member-like —
regardless of the underlying signal's sign convention. Per-chunk log-LRs
are clipped at ± `clip` to prevent any single outlier chunk from
dominating a multi-thousand-chunk doc score.

Attributes: `bw_m`, `bw_nm` (KDE bandwidths), `n_m`, `n_nm`
(calibration sample sizes), `_range` (signal range observed during fit).

---

## CLI

```
vgmia build-corpus     --config <yaml> [--config <yaml> ...] [--out-dir <dir>] [--sources <list>]
vgmia extract-signals  --model {vaultgemma|gemma2_2b} --config <yaml> [--config <yaml> ...]
                       [--corpus-dir <dir>] [--out-dir <dir>] [--batch-size <n>]
vgmia audit            [--signals-dir <dir>] [--corpus-dir <dir>] [--out-dir <dir>]
                       [--prereg <yaml>] [--base-config <yaml>] [--membership-tier {B,D}]
                       [--tier-d-path <path>]
vgmia compute-bound    --sigma <float> [--k <int>] [--out <json>]
vgmia calibrate        [--n-canary <n>] [--n-control <n>] [--n-distractor <n>]
                       [--out-dir <dir>] [--p1-corpus <dir>] [--target-tokens <n>]
                       [--batch-size <n>] [--quick]
vgmia version
```

Each shell-out subcommand is a faithful shim over its `scripts/`
driver (identical flag names, identical semantics).
`compute-bound` runs in-process. `--config` is repeatable on
`build-corpus` and `extract-signals`; later values override earlier
ones (last wins).

CLI integration tests in `tests/test_cli_integration.py` exercise
`--help` for every subcommand on every commit, plus an argparse-reach
test for each shell-out subcommand that catches CLI flag drift before
it ships. The Llama-3 cross-cutoff reference path
(`scripts/p2_6_cross_cutoff.py` + `scripts/p3_0_extend_refs.py`) is
**not yet wrapped** by the CLI in v0.1.x; see
`examples/vaultgemma_audit/reproduce.sh` for the direct invocation.

---

## What's *not* in the public API

These modules are internal and may change between minor versions:

- `vgmia.runner` — the per-chunk forward-pass driver consumed by
  `scripts/p2_extract_signals.py`. If you need a custom signal-
  extraction loop, copy this file rather than importing from it.
- `vgmia.aggregate` — the underlying aggregator functions; use
  `vgmia.audit.score_document` instead.
- `vgmia.metrics` — bootstrap and AUC primitives; use
  `vgmia.audit.headline_cell` instead.
- `vgmia.figures`, `vgmia.tables` — paper rendering helpers; live
  here for `scripts/p6_render.py` only.
- `vgmia.canary.*`, `vgmia.oracle`, `vgmia.manifest`, `vgmia.env`,
  `vgmia.model` — internal to the calibration / oracle / runtime
  pipelines.

If you need any of the above as part of your work, file an issue;
candidates for promotion to the public API are evaluated each minor
release.
