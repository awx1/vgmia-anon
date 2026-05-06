# Reproducing the VaultGemma-1B headline AUC

This example reproduces the paper's headline cell:

> **AUC = 0.576 [0.534, 0.619]** at TPR = 0.006 / FPR = 1%, on
> n_m = n_nm = 347 arxiv documents, under signal Min-K%++ (k = 20),
> reference vg − Llama-3, aggregator `lr_test`.

The example walks through all five framework components end-to-end and
ends with an `AuditReport` matching the paper's headline.

## What you'll need

| Resource | Purpose | Approx. cost |
|---|---|---|
| **GPU**: 1× A100-80GB (or H100) | VaultGemma-1B + Llama-3-8B forward passes | $1.50–3.00/hr |
| **Disk**: 100 GB ephemeral | Model weights + chunks.parquet + signal shards | local |
| **HF token** with access to `google/vaultgemma-1b` and `meta-llama/Meta-Llama-3-8B` | model downloads | free, gated |
| **arxiv.org access** | corpus build | free |
| **GitHub deploy key** (optional) | corpus build for the `github` domain | free |
| **Python 3.10+** with this repo installed | runs the pipeline | free |

Wall-clock estimate, end-to-end on a fresh A100:

| Phase | Time | Notes |
|---|---|---|
| P1 corpus build | 60–90 min | arxiv API + tex extraction; rate-limited |
| P2 signal extract (vg) | 90 min | 25k chunks × 1024 tokens, bf16 |
| P2 signal extract (Llama-3) | 90 min | same chunks, reference model |
| P3 score | 10 min | KDE + bootstrap |
| **Total**       | **~4 hr** | + model download (one-time, ~25 GB) |

## Step-by-step

The full sequence is implemented in [`reproduce.sh`](reproduce.sh). The
manual equivalent (matching what `reproduce.sh` runs) is:

```bash
# 0. Install vgmia and authenticate to HF.
pip install -e .
huggingface-cli login

# 1. Build the corpus (arxiv only; matches the paper's headline cell).
vgmia build-corpus \
    --config configs/corpus_arxiv_headline.yaml \
    --out-dir artifacts \
    --sources arxiv

# 2. Extract per-chunk signals on VaultGemma.
vgmia extract-signals \
    --model vaultgemma \
    --config configs/base.yaml \
    --corpus-dir artifacts/p1_corpus \
    --out-dir    artifacts/p2_signals

# 3. Extract per-chunk signals on the same-cutoff reference (Gemma-2-2B).
vgmia extract-signals \
    --model gemma2_2b \
    --config configs/base.yaml \
    --corpus-dir artifacts/p1_corpus \
    --out-dir    artifacts/p2_signals

# 4. Extract Llama-3-8B nll_mean (cross-cutoff reference).
#    Not yet wrapped by the CLI; calls scripts/p2_6_cross_cutoff.py directly.
python scripts/p2_6_cross_cutoff.py \
    --signals-dir artifacts/p2_signals \
    --corpus-dir  artifacts/p1_corpus \
    --out-dir     artifacts/p2_6_cross_cutoff \
    --ref-model   meta-llama/Meta-Llama-3-8B

# 5. Extend Llama-3-8B with min_k_pct_plus_20.
#    Not yet wrapped by the CLI; calls scripts/p3_0_extend_refs.py directly.
python scripts/p3_0_extend_refs.py \
    --corpus-dir artifacts/p1_corpus \
    --out-dir    artifacts/p2_signals/llama3_8b \
    --ref-model  meta-llama/Meta-Llama-3-8B

# 6. Score the headline cell + robustness aggregators.
vgmia audit \
    --signals-dir    artifacts/p2_signals \
    --corpus-dir     artifacts/p1_corpus \
    --out-dir        artifacts/p3_scores \
    --prereg         configs/score_headline.yaml \
    --base-config    configs/base.yaml \
    --membership-tier B

# 7. (Optional) compute the group-DP bound at the headline corpus's median k.
vgmia compute-bound --sigma 0.6143 --k 20 --out artifacts/d1_bound.json
```

## Expected output

After step 4, `artifacts/p3_scores/results.json` contains the headline
cell with the four robustness aggregators. The pre-registered cell
(arxiv / Min-K%++ k=20 / vg_minus_llama3 / `lr_test`) should be:

```json
{
  "auc":          0.576,
  "auc_ci_lo":    0.534,
  "auc_ci_hi":    0.619,
  "tpr_at_fpr_1": 0.006,
  "tpr_at_fpr_10": 0.141,
  "n_member":    347,
  "n_nonmember": 347
}
```

After step 5, `artifacts/d1_bound.json` contains:

```json
{
  "sigma":     0.6143,
  "k":        20,
  "eps_seq":   1.913563,
  "mu":        0.317673,
  "auc_bound": 0.999255
}
```

## Verifying reproduction

The above numbers should match `paper/main.pdf` Table 2 (headline) and
Figure 1 to ≤ 1e-3 absolute AUC. If your `auc` lands outside the
bootstrap CI of the paper's headline (`[0.534, 0.619]`), check:

1. **Corpus mismatch.** arxiv's API returns slightly different sets at
   different times; the headline corpus is fixed by `arxiv_id` in
   `artifacts/p1_corpus/manifest.json`. Diff your manifest against the
   paper's.
2. **Llama-3 weights.** Llama-3-8B has multiple checkpoint revisions
   on HF; pin the `revision=` argument matching the paper's record.
3. **Calibration / eval split RNG.** The default seed is `1337` and the
   split is `30/70`. If you change the seed, the headline AUC moves by
   ~ ±0.02; pin the seed.
4. **Model precision.** vgmia uses bf16 for forward passes; fp16 will
   produce slightly different per-token NLLs (cosmetic, ≤ 1e-3 AUC).
5. **HuggingFace versions.** `transformers >= 4.45` and a tokenizer
   that handles the Gemma-2-style chat template. Older `transformers`
   versions tokenize differently and break chunk alignment.

If the cell still differs, file an issue with your
`artifacts/p1_corpus/manifest.json`'s `code_sha` and the diff against
ours; the headline cell is the most-tested run in the project and a
divergence is meaningful.

## Audit-floor reproduction (optional)

The audit-floor pillar requires a calibration fine-tune at chosen ε.
The full sweep (v1, v2a, v2b, v3) takes ~ 8 GPU-hours on the same
hardware. Configs are at `configs/canary_v*.yaml`; outputs land in
`artifacts/p5_calibration/` and `artifacts/p5_canary_v*/`. After all
four runs:

```bash
vgmia calibrate \
    --n-canary 50 --n-control 50 --n-distractor 25 \
    --out-dir   artifacts/p5_canary_v3 \
    --p1-corpus artifacts/p1_corpus
```

The v3 nll_mean rescore should land at AUC = 0.602 [0.487, 0.714],
matching paper Table 3 row 5.

## Files in this example

```
examples/vaultgemma_audit/
  README.md                  this file
  expected_outputs.md        what each step should produce
  reproduce.sh               wrapper script: runs all 5 steps end-to-end
```

The configs the example consumes live in the top-level `configs/` so
that the same files drive both the example and the paper-result
reproduction (`scripts/`). See `docs/audit_protocol.md` for the
methodological contract.
