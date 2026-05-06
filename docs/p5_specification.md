# P5 specification — calibration sweep for ε-equivalent anchor

Derived from `docs/paper_outline.md`, decision D1.

P5's purpose is **not** "validate that the pipeline detects synthetic
canaries" (necessary but not sufficient). P5's purpose is to produce
the missing number **Y** in the abstract:

> "VaultGemma's empirical doc-level AUC of 0.576 [0.534, 0.619] is
> consistent with what we'd observe injecting noise at ε_eq ≈ **Y** in
> our calibration framework."

Y anchors pillar 3 quantitatively. Without it, the audit framework's
release is missing its load-bearing number.

---

## 1. Sweep range

**Primary sweep: 7 points at ε per sequence ∈ {1, 2, 4, 6, 8, 12, 16}.**

Rationale. Empirical anchors:

- Headline (pre-registered, conservative cross-cutoff cell):
  AUC **0.576** [0.534, 0.619].
  [Source: `artifacts/p3_scores/headline.json`]
- Strongest secondary (no reference subtraction; reported with
  caveat): AUC **0.815** [0.782, 0.847] on `nll_mean / vg_only / mean`.
  [Source: `artifacts/p3_scores/chunk_vs_doc.json`]

The bracket must contain both. Expectations from the linear-μ bound
[`artifacts/option1/bound_curve.parquet`]:

| ε per seq | bound at k=20 | calibration AUC at k=20 (expected) |
|---:|---:|---:|
| 1 | 0.94 | 0.55–0.65 |
| 2 | 0.999 | 0.65–0.75 |
| 4 | 1.0 | 0.75–0.85 |
| 6 | 1.0 | 0.80–0.90 |
| 8 | 1.0 | 0.85–0.92 |
| 12 | 1.0 | 0.88–0.95 |
| 16 | 1.0 | 0.90–0.97 |

Headline 0.576 plausibly lands at ε_eq ≈ 1–2; exploratory 0.815
plausibly lands at ε_eq ≈ 4–6. Seven points give us ~2 grid units of
resolution at each anchor.

**Fallback sweep (if GPU budget cut to 18-hour ceiling): 5 points at
ε ∈ {2, 4, 6, 8, 12}.** Loses ε=1 (under-bracketing the headline below)
and ε=16 (over-bracketing exploratory above), but keeps the dense
ε ∈ [2, 8] resolution where both anchors live.

**Do NOT use the {2, 8, 16} 3-point sweep.** Too coarse to pin ε_eq for
the headline; you'd report a 4× confidence interval on Y and the
abstract sentence would be uninformative.

## 1.1 Run order: anchor-first

Run the sweep in two phases:

**Phase A (anchor-first, gated):** ε ∈ {1, 8, 16}, in that order. These
three points span the whole bracket and let us validate monotonicity +
anchor-bracketing on a 3-point curve before committing the rest of the
GPU budget. After ε=16's per-run validator writes `validation.json`,
run `scripts/p5_midrun_check.py` (or wait for the scheduled cron to
fire it). The output `reports/p5_midrun_status.md` issues one of:

- **CONTINUE_FULL_SWEEP** — launch Phase B as scheduled.
- **ADJUST_RANGE_THEN_CONTINUE** — bracket fails on the high side
  (empirical AUC > calibration AUC at ε=16); revise Phase B before
  launching.
- **HALT** — per-run validator failure, non-monotonic curve, or
  empirical AUC below calibration AUC at ε=1; investigate before any
  further runs.

**Phase B (remaining, gated by Phase A):** ε ∈ {2, 4, 6, 12}.
Only launch if Phase A's verdict is `CONTINUE_FULL_SWEEP` (or its
adjusted variant).

This ordering bounds the worst-case GPU spend: if Phase A's verdict is
HALT, we've spent 3 fine-tunes (~9–18 GPU-h) instead of all 7
(~21–42).

## 2. Per-ε run specification

For each ε in the sweep:

1. **Calibration corpus.** Same ks_max-rebalanced arxiv splits used in
   P3 (`artifacts/p1_corpus`). DO NOT use the abstracts corpus
   (`artifacts/p1_corpus_abstracts`) — that's calibration-grade
   prose, but the point of P5 is to anchor the *headline* corpus's
   AUC, so calibration must use the same chunking + signal pipeline
   as P3.
2. **Synthetic canary set.** From P5's existing canary scaffold
   (`artifacts/p5_canary/manifest.json`): 200 canary docs + 200
   control docs + 491 distractor docs already generated.
   - Canaries: docs with hex-fingerprint substrings injected at three
     random positions (see canary generator).
   - Controls: docs with same length distribution but no injected
     fingerprints.
   - Distractors: held-out arxiv docs that are neither canary nor
     control; pad the calibration corpus to reach the same N as the
     headline.
3. **DP fine-tune.** VaultGemma-1B starting from released weights;
   Opacus 1.5.4 with patches; train on (canaries ∪ distractors) at the
   target ε (compute σ from ε_target, T, batch, N via
   `dp_accounting.TruncatedSubsampledGaussianDpEvent`); 1 epoch over
   the canary set.

   **Precision / accumulation profile (validated 2026-04-30):**
   - Forward pass under `torch.autocast(device_type='cuda',
     dtype=torch.bfloat16)`. Master weights stay in fp32; loss math
     (NLL aggregation), per-sample clipping, noise injection, and the
     optimizer step all run in fp32.
   - Gradient accumulation via `BatchMemoryManager(
     max_physical_batch_size=2)` wrapping the DP DataLoader. Logical
     batch is the value used for the privacy accountant
     (`TruncatedSubsampledGaussianDpEvent`); the BMM split does NOT
     change the privacy event composition (verified by step 4.5b).
   - **Prerequisite step:** before the first fine-tune,
     `python scripts/p5_opacus_patch.py --apply` must run on the
     instance. This patches `opacus/grad_sample/{embedding,linear}.py`
     to upcast `backprops` to fp32 at hook entry, neutralising the
     bf16 `scatter_add_` failure under autocast and keeping the entire
     per-sample-grad → clip → noise pipeline in fp32 (Jin et al.
     S&P 2022, arXiv:2112.05307: low-precision noise sampling admits up
     to 92.56% reconstruction success — DP-safer to keep noise in
     fp32). Patch matches PR #764's intent but reverses direction
     (cast UP, not DOWN); see `scripts/p5_opacus_patch.py` module
     docstring. Run `--revert` to restore the original files; backup
     copies are kept at `<opacus>/grad_sample/{embedding,linear}.py.unpatched`.
   - **DP-correctness gates** (must pass before any production run):
     - `scripts/p5_verify_embedding_patch.py` (step 4.5a): per-sample
       grad norms at fp32 batch=2 must match patched-vs-unpatched to
       rtol=1e-5.
     - `scripts/p5_verify_bmm_noise.py` (step 4.5b): with one logical
       batch (8) split into 4 micro-batches (2 each), the Opacus
       accountant must compose exactly 1 privacy event, and its
       reported ε must agree with a fresh PRV recomposition over the
       same `(σ, sample_rate, n_steps)` to ≤5%.
   - Per-fine-tune wall: ~3–6 hours on A100-80GB at the corpus size we
     have. Toy run (8 docs, 9 logical steps) at production
     batch=8/seq=1024 completed in 5.9 s with peak GPU 20.34 GB.
     7 fine-tunes = 21–42 GPU-hours. Budget hard-cap: 48 GPU-hours.
4. **Signal extraction on fine-tuned VG.** Reuse
   `scripts/p2_extract_signals.py --model vaultgemma_ft_eps{N}`.
   Output to `artifacts/p2_signals_calibration_eps{N}/`. Per-run wall:
   ~1 GPU-min (canary set is small).
5. **AUC computation.** Reuse `scripts/p3_score.py` against the canary
   labels. Compute on the same headline cell (`min_k_pct_plus_20 /
   vg_minus_llama3 / lr_test`) AND the strongest exploratory cell
   (`nll_mean / vg_only / mean`). Bootstrap CIs at doc level, 10k
   iters.
6. **Output.** A single JSON per ε in
   `artifacts/p5_calibration/eps{N}/results.json` with:

```json
{
  "eps_per_sequence": <float>,
  "sigma_used": <float>,
  "n_canary": 200,
  "n_control": 200,
  "headline_cell": {"auc": <float>, "ci_lo": <float>, "ci_hi": <float>,
                     "tpr_at_fpr_001": <float>},
  "exploratory_cell": {"auc": <float>, "ci_lo": <float>, "ci_hi": <float>,
                        "tpr_at_fpr_001": <float>},
  "wall_seconds_finetune": <float>,
  "wall_seconds_signal": <float>
}
```

6.5 **Per-run validator output.** After step 5 produces the per-ε
`results.json`, the per-run validator runs the four sanity checks (§3
acceptance criteria, applied to one run) and writes
`artifacts/p5_calibration/eps{N}/validation.json`:

```json
{
  "eps_per_sequence": <float>,
  "status": "PASS" | "FAIL",
  "checks": {
    "control_auc_in_range":          {"value": <float>, "ok": <bool>},
    "canary_nll_lower_than_baseline":{"value": <float>, "ok": <bool>},
    "monotonic_within_run":          {"ok": <bool>},
    "no_nans":                       {"ok": <bool>}
  },
  "headline_auc": <float>,
  "headline_ci_lo": <float>,
  "headline_ci_hi": <float>,
  "exploratory_auc": <float>,
  "exploratory_ci_lo": <float>,
  "exploratory_ci_hi": <float>,
  "n_canary": 200, "n_control": 200,
  "wall_seconds": <float>
}
```

This file is the contract `scripts/p5_midrun_check.py` consumes (Phase A
gating after ε ∈ {1, 8, 16}) and `scripts/p5_aggregate.py` consumes
(final aggregation across all ε). A run with `status = FAIL` blocks both.

7. **Aggregation.** A driver script
   `scripts/p5_aggregate.py` reads all per-ε JSONs and emits:
   - `artifacts/p5_calibration/curve.parquet`: ε vs AUC table for both
     cells.
   - `artifacts/p5_calibration/eps_eq.json`: the inverted lookup. Given
     empirical AUC = 0.576 (headline) and 0.815 (exploratory), find the
     ε on the calibration curve where the calibrated-AUC matches.
     Linear-interpolation between bracketing sweep points; bootstrap
     a CI on Y from the calibration-curve bootstrap CIs.
   - `artifacts/p5_calibration/figure_eps_calibration.{pdf,png}`: F4 of
     the paper. ε on x-axis (log scale), AUC on y-axis, two curves
     (headline cell, exploratory cell), VaultGemma's empirical AUC
     marked as a horizontal line, ε_eq marked as a vertical drop.

## 3. Acceptance criteria

P5 outputs the abstract-anchor number **Y** if and only if:

- All 7 (or fallback 5) ε points complete with non-degenerate AUCs.
- The calibration curves are monotonic (ε up → AUC up); a non-monotonic
  curve indicates fine-tune instability and must be re-run.
- The empirical headline AUC 0.576 lies *strictly* between the curve's
  smallest and largest values. If 0.576 < curve(ε=1), report Y < 1
  with a "below sweep range" caveat. If 0.576 > curve(ε=16), the sweep
  was too tight; extend.
- Calibration diagnostic: control-doc AUC at every ε must be in
  [0.45, 0.55] (i.e., calibration is honest — controls are not
  detectable as members regardless of ε).

If any criterion fails, halt and revise before reporting Y.

## 4. Deliverables checklist

Before P5 reports complete:

- [ ] `artifacts/p5_calibration/eps{N}/results.json` for each ε in sweep.
- [ ] `artifacts/p5_calibration/curve.parquet`.
- [ ] `artifacts/p5_calibration/eps_eq.json` with Y for headline and
      exploratory.
- [ ] `artifacts/p5_calibration/figure_eps_calibration.pdf` (F4).
- [ ] `reports/p5_summary.md`: paper-facing prose with Y, the sweep
      curve table, and the calibration-honesty diagnostic on controls.

## 5. What this spec deliberately does NOT include

- A canary fingerprint-recovery rate sweep (different question — that's
  the "is the framework detecting *anything*?" check, valuable but not
  the abstract-anchor number).
- A multi-domain calibration (single-domain caveat is acknowledged in
  §9 of the paper; multi-domain calibration belongs in v2).
- A Tier-D rerun (Option A: dropped; see
  `reports/p4_tier_d_final_status.md`).

## 6. Risk register

- **Risk: fine-tune instability at small ε.** ε=1 may produce a model
  that hasn't actually moved from VaultGemma's released weights;
  AUC indistinguishable from baseline. Mitigation: include a sanity
  check that calibrated-VG-eps1's NLL on canaries is meaningfully lower
  than baseline-VG's NLL on the same canaries.
- **Risk: ε_eq doesn't bracket.** Empirical 0.576 below ε=1's curve.
  Mitigation: report "ε_eq < 1" with caveat; document the failure
  mode; do not extend the sweep below ε=1 (the framework's calibration
  granularity becomes meaningless there).
- **Risk: exploratory 0.815 above ε=16.** Possible if the headline
  corpus has more memorization than calibration canaries. Mitigation:
  caveat that the exploratory cell's anchor lies above the calibration
  range; the headline-cell anchor is what's load-bearing.
- **Risk: 48-GPU-hour budget overrun.** Switch to fallback 5-point
  sweep early; do not let a single fine-tune exceed 8 hours of wall.
