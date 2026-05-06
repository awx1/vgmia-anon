# Paper outline — VaultGemma document-level audit

**Target:** NeurIPS 2026 Datasets & Benchmarks track (primary). 9 pages
main + appendix.

**Working title:** *Document-level membership inference is not bounded
by per-sequence DP: an audit framework for released DP-pretrained LLMs.*

## Decisions made up front

- **D1. P5 contribution: audit floor + epistemic-uncertainty
  triangulation** (reframed 2026-05-01 from the original ε_eq map
  plan). The pre-registered 7-point ε sweep was abandoned after the
  first four anchoring runs (v1 tiebreaker, v2 tiebreaker, v2 upper
  anchor at ε=64, v3 Carlini-style health check) produced an empirical
  audit floor in AUC ∈ [0.50, 0.60] across all canary designs and
  ε ∈ [8, 64] tested. The audit floor + the linear-μ bound bracket
  the residual epistemic uncertainty for VaultGemma's doc-level MIA.
  See `reports/p5_calibration_findings.md` for the full data.
- **D2. Methodological findings stay in main paper as §7** (~1 page,
  three subsections at ~1/3 page each). Spinning out is more work and
  the findings' force depends on the empirical context this paper
  provides.
- **D3. Abstract leads with (c) framework release**, because we're
  targeting D&B track. (b) accounting gap is sentence 2; (a) empirical
  measurement is sentence 3. Reviewer-categorization shape: benchmark
  paper with empirical and theoretical anchors.
- **D4. Single-domain caveat: (i) acknowledge in limitations**, hedge
  appropriately, frame the framework as the multi-domain enabler. NeurIPS
  May deadline doesn't accommodate option (ii)'s extra 1–2 weeks of
  corpus work, and the framework story is stronger if v1 ships now and
  multi-domain follows in v2.

---

## 1. Abstract (~150 words)

- Lead: We release **vgmia**, a document-level audit framework for
  DP-pretrained LLMs, applied to the first flagship release (Google's
  VaultGemma-1B, ε=2.0 per 1024-token sequence).
- Per-sequence ε does not constrain document-level membership: the
  group-DP bound on doc-MI AUC becomes vacuous (≥ 0.95) at k ≥ 11.0
  chunks per doc, well below typical document sizes (k≈18–25). [Source:
  `reports/p3_5/summary.md`, `artifacts/p3_5/critical_thresholds.json`]
- Empirical doc-level AUC on arxiv = **0.576 [0.534, 0.619]**, n=347
  m + 347 nm (pre-registered cell, conservative cross-cutoff Llama-3
  reference). [Source: `artifacts/p3_scores/headline.json`]
- Pillar 3 — calibration framework + **audit floor**: across four
  canary designs and ε ∈ [8, 64], the framework's pre-registered
  audit signals (doc-mean NLL, Min-K%) recover AUC in **[0.50, 0.60]**
  at single-occurrence canary frequencies. The empirical 0.576 falls
  inside this floor band; the linear-μ group-DP bound at k=20 is
  ≥ 0.99. **The floor and the bound bracket an epistemic uncertainty
  the empirical measurement alone cannot resolve.** This triangulation
  characterizes the residual uncertainty rather than implying a single
  ε_eq.
- Four methodological findings emerge as paper-grade contributions
  (cross-cutoff signal interaction; two oracle-failure modes;
  Min-K%++ inversion on high-entropy unique-prefix canaries — see §7).

## 2. Introduction (~1 page)

- DP-pretrained LLMs ship guarantees as per-sequence ε (VaultGemma:
  ε=2.0 per 1024 tokens). Real users care about **document-level**
  privacy, where a doc spans many sequences.
- Group-DP composition gives a bound on per-doc protection: linear-μ
  group privacy (Mahloujifar 2022 / Ganesh 2024). Applied to
  VaultGemma's σ=0.6143, that bound is **0.794 at k=5**, **0.999 at
  k=20**, **vacuous (≥0.95) at k ≥ 11**. [`reports/option1/decision.md`]
- Empirical question: how close to that bound do real attacks get?
  Answer: empirical doc-MI AUC ≈ 0.72 at k=18 (D2 result), ≈ 0.58 in
  the conservative pre-registered cell, ≈ 0.81 in the strongest
  exploratory cell.
- Contributions:
    1. First document-granular audit of a flagship DP-LLM.
    2. The accounting gap (released ε vs. doc-MI bound) at typical k.
    3. The vgmia framework (corpus build, signal extraction, calibrated
       aggregation, bound computation, canary-anchored audit floor +
       epistemic-uncertainty triangulation).
    4. Four paper-grade methodological findings (§7).
- Figure 2 (gap-characterization, see §5): `artifacts/p3_5/gap_characterization.pdf`.

## 3. Background (~0.5 page)

- DP-SGD and the per-sequence guarantee. VaultGemma's accounting:
  TruncatedSubsampledGaussianDpEvent + N=7×base sequences.
- Group privacy: Vadhan / Mahloujifar / Ganesh, linear-μ form.
- Prior MIA on pretrained LMs: Carlini 2021 (extraction); Shi 2024
  (Min-K%++); Duan 2024 (cross-model reference); Mahloujifar 2022
  (group-DP attack bounds).
- **Two accountants in this paper.** VaultGemma's released ε=2 per
  sequence is computed under TruncatedSubsampledGaussianDpEvent
  composed via PLD (the accountant Google's paper used). Our
  *calibration* fine-tunes (§5 P5 sweep, ε ∈ {1, 8, 16}) are run with
  Opacus 1.5.4, whose DP-SGD path composes PoissonSampledDpEvent and
  exposes a PRVAccountant. We compute σ for each calibration ε against
  the same PRV accountant Opacus actually composes — verified by
  scripts/p5_verify_bmm_noise.py 4.5b, where Opacus' history reads
  `[(σ, sample_rate, n_steps)]` exactly. This is *honest methodology*,
  not a flaw: the two accountants describe the same DP-SGD mechanism
  under different sub-sampling models (truncated-fixed vs. Poisson),
  and we report the one that matches the training pipeline that
  produced each model. Practitioners reproducing VaultGemma's
  pretraining ε must use Truncated+PLD; practitioners running our
  calibration sweep with Opacus must use Poisson+PRV. Mixing them
  silently is the failure mode this note exists to flag.

## 4. Threat model (~0.5 page)

- Adversary gets full LM weights and the released training-data manifest.
- Adversary chooses query documents; computes per-doc test statistic; one
  threshold for the corpus.
- Splits via date cutoff (Gemma-2 family cutoff 2024-06-01).
- In scope: doc-level MIA via aggregated chunk signals; cross-cutoff
  reference subtraction.
- Out of scope: extraction; cross-document fact extraction; targeted
  prompts.

## 5. The accounting gap (~1 page)

- Bound curve for VaultGemma (σ=0.6143, ε per sequence=2.0):
  AUC ≤ 0.794 (k=5), 0.946 (k=10), **first vacuous at k=15**,
  saturated by k=30. [`artifacts/option1/bound_curve.parquet`,
  `decision.md`]
- Critical-ε analysis: to make the bound informative (AUC≤0.70) at
  typical k, ε per sequence would need to drop from **2.0 → 0.296**
  at k=20 (and σ to climb to 0.691, +1.13×).
  [`artifacts/p3_5/critical_thresholds.json`]
- Implication: the released privacy guarantee binds the per-sequence
  adversary but does not bind a doc-level adversary at typical
  document sizes.
- **Figure 2** (gap characterization, the §5 anchor figure):
  `artifacts/p3_5/gap_characterization.pdf`.
  Two panels: empirical-vs-bound across k, and σ-sensitivity for
  k ∈ {5, 10, 20, 50}.

## 6. Empirical document-level MI (~1.5 pages)

### 6.1 Pre-registered headline

- Cell: arxiv / `min_k_pct_plus_20` / `vg_minus_llama3` / `lr_test`.
- AUC = **0.5764 [0.5340, 0.6191]**; TPR@FPR=1% = 0.006; TPR@FPR=10% =
  0.141; log-AUC = 0.176; n_m = 347, n_nm = 347.
  [`artifacts/p3_scores/headline.json`]
- Pre-registered before any eval data was inspected; calibration
  diagnostics (`calibration_diagnostics.json`) green for the headline
  cell.

### 6.2 Chunk-vs-doc lift

- On the headline reference (`vg_minus_llama3`) with `nll_mean`:
  chunk-level AUC = **0.660** → doc-level (mean agg) = **0.756**,
  Δ = **+0.096** [+0.074, +0.118]. [`artifacts/p3_scores/chunk_vs_doc.json`]
- The same lift on the headline cell (Min-K%++ + `lr_test`):
  chunk-level 0.480 → doc-level 0.576. The chunk-level number is
  *below 0.5* because the cross-cutoff residual flips signal sign
  on Min-K%++; aggregation under the sign-agnostic LR-test recovers
  it. The chunk→doc finding is the basis of pillar 1 (per-sequence ε
  ≠ per-doc privacy).

### 6.3 Length curve

- Three valid bins on the headline cell:
  [5-10]: n=285, AUC 0.564 [0.502, 0.633];
  [11-25]: n=313, AUC 0.623 [0.562, 0.685];
  [26-50]: n=88, AUC 0.517 [0.392, 0.640]. [`length_curve.json`]
- All CIs overlap. No reportable length monotonicity at this corpus
  size.
- Reported as a not-detected effect; consistent with the bound's
  vacuousness across the same range.

### 6.4 Reference-model ablation (1 paragraph + table)

- `vg_only` and `vg_minus_g2` numbers reported as secondary; full
  side-by-side in Appendix C. The headline pre-registered
  `vg_minus_llama3` is the conservative cell; `vg_only` recovers
  more apparent signal but conflates membership with content drift.

### 6.5 What we report explicitly does NOT include

- Tier-D oracle-confirmed members (Option A — see §7.2/§7.3 and
  Appendix A). Tier-B (split labels) is the sole basis for membership
  in §6.
- A specific ε_eq number for the empirical headline AUC.
  P5's calibration runs (§8) produce an empirical **audit floor**
  in AUC ∈ [0.50, 0.60] across four canary designs and ε ∈ [8, 64]
  under doc-mean NLL and Min-K%. The empirical 0.576 sits inside
  this floor band; the linear-μ bound at k=20 is ≥0.99. The floor
  and the bound together bracket an **epistemic uncertainty** that
  the empirical measurement alone cannot resolve (whether VaultGemma
  has small-but-real doc-level leakage or whether the framework's
  audit pipeline cannot distinguish that hypothesis from
  audit-floor-bounded inference of a fully DP-private model).
  See `reports/p5_calibration_findings.md` and §8.

## 7. Methodological findings (~1 page)

- Source doc: `reports/methodological_findings.md` (paper-ready prose
  for all three).

### 7.1 Cross-cutoff reference subtraction × signal choice

- Rule-of-thumb: gap_ratio = |target gap| / |reference gap|. ≥5 safe;
  <2 refuse.
- On this corpus: nll_mean has gap_ratio ≈ 25 (clean residual);
  Min-K%++ has gap_ratio ≈ 0.7 (over-corrects, sign flips).
  [Source: `reports/p3_triage.md`, P3 ref-diff diagnostic.]
- Implication: practitioners running cross-cutoff MIA on natural data
  must compute gap_ratio before locking in the headline reference.

### 7.2 Oracle failure on structured corpora

- Verbatim-decode oracle on arxiv tex sources classified 23/496 docs as
  Tier-D. Manual spot-check: **0/10 REAL_MEMORIZATION** (all templated:
  PostScript paths, `<graphics>` tags, hex bitmaps, theorem-env lists,
  whitespace, dividers). [`reports/p4_oracle_validation.md`,
  `p4_oracle_spot_check.md`]
- Boilerplate filter is necessary but not sufficient. Manual
  spot-check ≥80% REAL_MEMORIZATION must gate any Tier-D claim.

### 7.3 Oracle failure on prose corpora

- Retried the oracle on arxiv abstracts only (clean prose, 311 member
  candidates). **0/308 docs classified as Tier-D at any threshold;**
  min edit_ratio = 0.4265.
  [`reports/p4_tier_d_final_status.md`,
  `artifacts/p4_oracle_abstracts/manifest.json`]
- The tight-threshold/loose-threshold tradeoff has no usable operating
  point: tight misses real memorization on prose; loose admits
  structural prediction in any structured-content regime.
- Implication: verbatim-decode oracles are the wrong tool for
  natural-language audit MIA. **Option A adopted** for this paper:
  Tier-D dropped, Tier-B (split labels) is the sole membership source.

### 7.4 Min-K%++ inverts on high-entropy unique-prefix canaries

- Re-scored the v3 ε=8 fine-tune checkpoint (32-token unique random
  secret prefix per canary, 992-token LM-generated body, n=50,
  3× repetition) with three signals
  [`reports/p5_v3_signal_diagnostic.md`,
  `artifacts/p5_canary_v3/run1_eps8/diag_signal/scores.json`]:
  - `nll_mean` (Carlini 2021):    AUC = 0.6024 [0.487, 0.714]
    (canaries score lower NLL — member-like, expected direction)
  - `min_k_pct_20` (Shi 2023):    AUC = 0.5908 [0.480, 0.702]
    (member-like, expected direction)
  - `min_k_pct_plus_20` (Zhang 2024): AUC = **0.4056** [0.294, 0.515]
    (canaries score *higher* than controls — **inverted**)
- The inversion is mechanistic. Min-K%++ normalizes each token's
  log-prob by the model's vocab-mean and vocab-std at that position,
  then aggregates the bottom-K%. Its purpose is to flag tokens that
  are surprising *relative to the model's per-position distribution*.
  Random-token secret prefixes are exactly the case where this
  normalization breaks: the secrets are uniformly sampled from VG's
  256k vocab, so they look "vocab-typical" to the normalizer
  (μ ≈ 0, σ ≈ 1 for each token). Meanwhile, the body's natural-
  language tokens look more atypical relative to the vocab average
  (e.g. high-frequency content words have very high z-score under
  vocab normalization). Min-K%++ therefore systematically scores
  high-entropy synthetic canaries as *less* memorized than natural-
  language controls — the wrong direction.
- Practitioner implication: when calibrating MIA on synthetic
  high-entropy canary corpora, do NOT use Min-K%++ as the audit
  signal. Use raw doc-mean NLL or Min-K% (un-normalized). The
  vocab-normalization is appropriate only when canaries are drawn
  from the same distribution as controls.
- This finding generalizes a known concern in the MIA literature
  about distribution-mismatch between members and audit-side
  reference distributions; we surface it as a concrete
  signal-design failure under a popular audit signal.

## 8. The vgmia audit framework (~1 page)

- Five components:
    1. **Corpus build** (`scripts/p1_*.py`): pre/post-cutoff date split,
       deduplication, per-domain rebalancing, ks_max sanity.
    2. **Signal extraction** (`p2_extract_signals.py`): per-chunk
       nll_mean, Min-K%++ k=20, zlib_ratio; ref-diff against same- and
       cross-cutoff models.
    3. **Calibrated aggregation** (`p3_score.py`): KDE LR-test; mean;
       trimmed; geomean. Fixed pre-registration.
    4. **Bound computation** (`d1_bound.py`, `bounds.py`): linear-μ
       group-DP AUC bound; gap-vs-empirical comparison.
    5. **Canary calibration framework** (P5). Validated end-to-end:
       memory probe 20 GB at production config, DP-SGD correctness
       gates pass (4.5a embedding-patch fp32 grad-norm match rtol=1e-5;
       4.5b Opacus history shows 1 privacy event per logical batch
       with 0% recomposition delta), validator + bootstrap CIs
       reproducible. **Calibration finding:** see §6.5 below.
- **Pillar 3 contribution (reframed 2026-05-01): audit floor +
  epistemic-uncertainty triangulation.** The original spec proposed
  an "ε_eq ≈ Y" abstract sentence calibrated by sweeping
  ε ∈ {1, 2, 4, 6, 8, 12, 16}. P5's four anchoring runs (v1
  tiebreaker, v2 tiebreaker, v2 upper anchor at ε=64, v3 Carlini-
  style health check with 3× repetition) produced an empirical
  **audit floor**: AUC ∈ [0.50, 0.60] under doc-mean NLL and
  Min-K%-aggregated signals, **across all four canary designs at
  all ε we tested**. The floor is signal-specific (doc-mean and
  min-k% share it; per-token signals on canary secret positions
  might not — out of scope for v1) and corpus-specific (single-
  occurrence, ≤3× repetition). It is *not* a low-noise bound on
  what an adversary can do. It IS the empirical measurement-
  sensitivity ceiling of the framework's pre-registered audit at
  document granularity.
- **Triangulation.** Pillar 1 measures empirical doc-MIA AUC = 0.576
  [0.534, 0.619]. Pillar 2's bound at k=20 is ≥0.99. The audit
  floor is ≈0.60. The empirical 0.576 falls inside the floor; the
  bound is far above. The framework cannot, on its own, resolve
  whether VaultGemma exhibits "small-but-real doc-level leakage
  producing AUC ≈ 0.576" or "audit-floor-bounded inference on a
  fully DP-private model." Both are consistent with the data.
  This **localizes VaultGemma in this gap and characterizes the
  residual uncertainty**; it does not eliminate it.
- **F4** (planned, see "Figures" section): visualizes the
  triangulation — the audit-floor band, the bound curve vs k, the
  empirical headline as a horizontal CI band, and the four
  calibration anchoring points. The visual story is the gap between
  floor (~0.60) and bound (~0.99) is the regime of epistemic
  uncertainty.
- **Updated abstract anchor** (§1, sentence 4): "Across four canary
  designs and ε ∈ [8, 64], the framework recovers AUC in [0.50, 0.60]
  — the audit floor at single-occurrence canary frequencies. The
  empirical 0.576 falls inside this floor band; the linear-μ bound
  at k=20 is ≥0.99. The floor and the bound bracket an epistemic
  uncertainty the empirical measurement alone cannot resolve."
  See `reports/p5_calibration_findings.md` for the full data.
- Reproducibility: seed=1337 throughout; `pyproject.toml`-pinned
  versions; figures regenerable from cached parquets.

## 9. Discussion + limitations (~0.5 page)

- **Single-domain.** arxiv only; gh and wiki failed under cross-cutoff
  (Appendix B documents the failure modes). Multi-domain extension
  follows naturally from the framework — out-of-scope for v1.
- **Reference-model dependence.** Cross-cutoff Llama-3 chosen because
  its cutoff strictly precedes the member boundary; same-cutoff Gemma-2
  conflates membership with content drift (§7.1). Practitioners with a
  different available reference will get different numbers.
- **Tier-D dropped.** §7.2 + §7.3 documents the oracle's failure;
  paper-facing membership is split-label only.
- **What future DP-LLM releases should run.** v0 audit: gap_ratio
  diagnostic; group-DP bound at the relevant document granularity;
  empirical MIA with a cross-cutoff reference; canary-anchored audit-
  floor diagnostic to characterize epistemic uncertainty
  (per `reports/p5_calibration_findings.md`).

## 10. Conclusion (~0.25 page)

- The released ε does not bind the doc-level adversary at typical k.
- Empirical doc-MIA on arxiv sits at **0.576** (conservative
  pre-registered cell) — a leakage rate the published guarantee neither
  permits nor forbids at this granularity.
- vgmia is the audit substrate; future DP-LLM releases need an audit
  like it.

---

## Appendix outline

- **A. Tier-D oracle failure analysis.** Both attempts in full;
  spot-check examples; `p4_tier_d_final_status.md` reproduced.
- **B. Per-domain results.** github (failed under ref-diff: Appendix
  C of P2.5); wiki (N=10/10 chunks, underpowered).
- **C. Reference-model sensitivity.** vg_only vs vg_minus_g2 vs
  vg_minus_llama3 across all signals; the gap_ratio table inline.
- **D. Pipeline validation via canaries.** P5 details: four canary
  designs (v1 arxiv+sparse fingerprints, v2 LM whole-doc, v2 upper
  anchor at ε=64, v3 Carlini-style 32-tok unique secret + 3× rep);
  audit floor result (AUC ∈ [0.50, 0.60] across all designs);
  per-canary NLL deltas (the per-canary memorization signal);
  v3 multi-signal rescore (nll_mean / Min-K% / Min-K%++); and the
  epistemic-uncertainty triangulation versus the linear-μ bound.
  See `reports/p5_calibration_findings.md` and F4.
- **E. Reproducibility.** Seeds, library versions, framework usage,
  config templates.

---

## Figures

Canonical numbering as of 2026-05-01 (post P5 close, P6 start). See
`reports/p6_outline_audit.md` for the renumbering rationale.

- **F1.** Headline AUC + ROC. Single-panel paired bar chart of AUC
  under three references (vg_only, vg_minus_g2, vg_minus_llama3) plus
  ROC curve for the headline configuration. §6.1.
  Source: `artifacts/p3_scores/results.json`,
  `artifacts/p3_scores/headline.json`.
  Output: `artifacts/p6_figures/f1_headline.{pdf,png}`. **GAP (P6 tier-1).**
- **F2.** `artifacts/p3_5/gap_characterization.pdf` — empirical-vs-
  bound + σ-sensitivity. §5. **DONE.**
- **F3.** Chunk vs. document AUC. Paired bars per signal showing
  chunk-level AUC vs. document-level AUC, headline signals only.
  Annotates the +0.10 lift that motivates document-level analysis. §6.2.
  Source: `artifacts/p3_scores/chunk_vs_doc.json`.
  Output: `artifacts/p6_figures/f3_chunk_vs_doc.{pdf,png}`. **GAP (P6 tier-1).**
- **F4.** `artifacts/p5_calibration/figure_eps_calibration.pdf` —
  audit floor + bound + empirical headline triangulation. §8. **DONE.**
- **F5.** Reference-model sensitivity forest plot. Headline AUC under
  each reference, with 95% CIs. Vertical dashed line at the headline
  value. §6.4 / Appendix C.
  Source: `artifacts/p3_scores/results.json` filtered to headline
  aggregator across references.
  Output: `artifacts/p6_figures/f5_reference_sensitivity.{pdf,png}`.
  **GAP (P6 tier-2).**
- **F6.** Per-domain summary. Bar chart, x = domain (arxiv/github/wiki),
  y = AUC. Annotates the github (failed under ref-diff) and wiki
  (underpowered N=7) failure modes. Appendix B.
  Source: same as F5.
  Output: `artifacts/p6_figures/f6_per_domain.{pdf,png}`.
  **GAP (P6 tier-2).**

## Tables

- **T1.** Main results. Rows: aggregator (mean, geometric_mean,
  trimmed_mean, lr_test). Columns: AUC, TPR@1%FPR, TPR@10%FPR with
  95% CIs. Headline domain (arxiv) only, single reference (Llama-3).
  §6.1. The table the abstract's headline number cites.
  Source: `artifacts/p3_scores/results.json`.
  Output: `artifacts/p6_figures/t1_main_results.tex`. **GAP (P6 tier-1).**
- **T2.** Reference-model sensitivity. Appendix C. **GAP (P6 tier-2).**
- **T3.** Per-domain results. Appendix B. **GAP (P6 tier-2).**
- **T4.** Tier B vs Tier D. Appendix A. Notes the Option A failure
  (Tier-D dropped). **GAP (P6 tier-2).**
- **T5.** Pipeline validation summary. Appendix D. From P5's audit
  floor + 4.5a/4.5b correctness gates + per-canary NLL deltas.
  **GAP (P6 tier-2).**

---

## What P5 produced (closed 2026-05-01)

- Audit floor: AUC ∈ [0.50, 0.60] across four canary designs at ε ∈
  [8, 64] under doc-mean NLL and Min-K%-aggregated signals.
- Four anchoring runs: v1 (arxiv + sparse fingerprints), v2 (LM whole-
  doc) at ε=8, v2 upper anchor at ε=64, v3 (32-tok unique secret + 3×
  repetition) at ε=8.
- Per-canary NLL deltas: 0.014 (v2 ε=8) → 0.046 (v2 ε=64) → 0.20 (v3
  ε=8). Monotonically growing with canary strength; the framework
  detects per-canary memorization.
- Framework infrastructure validation: 4.5a (embedding-patch fp32
  grad-norm match rtol=1e-5), 4.5b (Opacus history shows 1 privacy
  event per logical batch with 0% recomposition delta), validator +
  bootstrap CI reproducible.
- F4 figure: audit floor + bound + empirical triangulation, rendered
  to `artifacts/p5_calibration/figure_eps_calibration.{pdf,png}`.
- §7.4: fourth methodological finding (Min-K%++ inversion on high-
  entropy canaries) added.

## What P6 must produce

Canonical list from `reports/p6_outline_audit.md`. Tier-1 are the
must-have-for-headline deliverables; tier-2 are appendix-grade.

Tier-1: F1 (headline AUC + ROC), F3 (chunk vs. doc), T1 (main results),
provenance.json mapping table cells to source rows.

Tier-2: F5 (reference-model sensitivity), F6 (per-domain), T2/T3/T4/T5.

Polish + arxiv submission run last across follow-on sessions.

## What P7 must produce (post-paper)

- vgmia as a packaged framework with documented entrypoints.
- Audit-as-CI: a reference invocation that another DP-LLM release can
  run.
- Inclusion of the gap_ratio + spot-check gates from §7.

---

## Open gaps (must close before submission)

P5 gaps (GAP-P5, GAP-Y, GAP-F4) closed 2026-05-01: P5 was reframed
to audit floor + epistemic-uncertainty triangulation; F4 rendered.

1. **GAP-figs.** F1, F3, F5, F6 unplotted (per renumbered list above).
   Tier-1 F1 + F3 are this session's deliverables; tier-2 F5 + F6
   defer to follow-on P6 sessions.
2. **GAP-tables.** T1 unfinalized (this session); T2/T3/T4/T5 deferred.
3. **GAP-name.** "vgmia" is the working name; commit to a final.
4. **GAP-cite.** Cross-cutoff finding (§7.1) and Min-K%++ inversion
   (§7.4) need closer literature passes for related work.
