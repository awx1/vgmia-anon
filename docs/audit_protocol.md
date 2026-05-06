# Audit protocol — methodological contract

This document specifies what `vgmia` audits, what it does not, and the
shape of the inputs and outputs that the framework's headline cell
expects. It is the methodological contract behind §3 (threat model)
and §7 (framework) of the companion paper.

If your release falls outside the audit protocol below, vgmia will
either (a) refuse to designate a headline cell, or (b) produce a
warning that the output is interpretable only under the noted caveat.

---

## 1. What is being audited

A single released checkpoint of a DP-pretrained language model, plus
its public training-data manifest (release-date cutoff, documented
chunking schedule, documented `(σ, ε, δ)` accountant parameters).

The framework asks one question:

> Given a pre-registered threat model, how well can a document-level
> membership-inference adversary distinguish documents that were in the
> training corpus from documents that were not?

It answers it with three numbers — the bound, the empirical AUC, and
the audit floor — and a triangulation that locates the residual
epistemic uncertainty between them.

## 2. What is *not* audited

- **Verbatim training-data extraction.** vgmia does not assess whether
  any specific document can be reconstructed from the model.
- **Targeted prompt-engineered attacks.** The audit's signal is
  next-token log-likelihood under the released checkpoint; prompt-
  designed extraction (Carlini et al. 2023) is out of scope.
- **Cross-document fact extraction.** The audit's threat model treats
  each document independently.
- **Side-channel signals from the training pipeline.** Training-time
  gradient leaks, optimizer-state leaks, and infrastructure-side-channel
  attacks are not modeled.
- **Models that are not DP-pretrained.** The accounting bound assumes
  DP-SGD with a documented noise multiplier. Models trained with
  output-perturbation, PATE, or no DP at all do not have a meaningful
  group-DP bound to compare against, and the audit's pillar 2 (the
  bound) is not interpretable.

## 3. Threat model

| Property | Value |
|---|---|
| Adversary access to target | White-box weights, white-box log-likelihood; no gradients, no optimizer state. |
| Reference model access | A second public LM with a strictly later (or strictly earlier) date cutoff than the target. Must be of comparable size; vgmia does not enforce this but flags small references. |
| Corpus access | Public; corpus build is from documented sources (arxiv, github, c4, wiki) at known cutoff dates. |
| Decision rule | One corpus-wide threshold on a per-document score. No per-document threshold. |
| Granularity | Document-level membership only. |

The headline attack vgmia runs exercises **only the log-likelihood
interface**; the white-box weight access is in scope but unused. A
black-box log-likelihood-only adversary obtains the same headline AUC.

## 4. Splits and labels

### Member / non-member splits

vgmia's default split is by **release date**. Documents published
before the target's training cutoff are member candidates; documents
published after are non-members. The reference model's cutoff must
either (a) precede *both* slices, or (b) post-date the target's cutoff
by enough margin to guarantee post-cutoff non-members are also
out-of-distribution for the reference. vgmia warns when the cutoff
buffer is < 30 days.

### Tier-B vs Tier-D

- **Tier-B** (default, recommended): membership labels are derived
  purely from the date-cutoff split. No per-document oracle; pre-
  registered protocol.
- **Tier-D** (optional, gated): membership confirmed by a verbatim-
  decode oracle. Two `findings.tex` failure modes — structured-corpus
  silent-fail (§6.2) and prose no-usable-operating-point (§6.3) —
  caused us to **drop Tier-D** in our paper's headline cell. vgmia's
  oracle scaffolding is in `vgmia.oracle` but the framework
  recommends Tier-B for natural-language audit corpora.

## 5. Inputs the framework expects

### Per-chunk signals (post `vgmia.signals`)

A `chunks.parquet` with at least:

- `doc_id: str`
- `chunk_idx: int`
- one or more signal columns (e.g., `nll_mean`, `min_k_pct_20`, etc.).
- if a reference is in use, the corresponding `_ref` columns the
  reference subtraction expects (e.g., `nll_mean_ref_llama3`).

### Pre-registration manifest

A YAML config that locks: `domain`, `signal`, `reference`, `aggregator`,
`calibration_split_frac`, `bootstrap_n`, `seed`. Locked at a known git
SHA *before* any evaluation data is inspected. The lock is checked
against `git rev-parse HEAD` at audit time and recorded in the
`AuditReport.metadata` (TODO in v0.2: this is not yet enforced — the
v0.1 release records the SHA but does not refuse a non-locked run).

### Calibration / eval split

vgmia recommends 30/70 calibration/eval, stratified by chunk count.
The split is RNG-seeded; the seed is part of the pre-registration
manifest.

## 6. Outputs the framework produces

### Pillar 1 — empirical headline (`vgmia.audit.headline_cell`)

`AuditReport`:
- `auc`, `auc_ci_lo`, `auc_ci_hi`: doc-level AUC + bootstrap 95% CI.
- `tpr_at_fpr_1`, `tpr_at_fpr_10`: TPR at fixed FPR.
- `n_member`, `n_nonmember`: eval document counts.
- `aggregator`, `signal`, `reference`, `n_bootstrap`: provenance.

Robustness aggregators (`mean`, `trimmed_mean`, `geometric_mean`) are
also reported but the pre-registered headline aggregator is the only
one designated as such.

### Pillar 2 — group-DP bound (`vgmia.bounds.linear_mu_group_auc_bound`)

For the released `(σ, ε, δ)` and the corpus's chunk-count
distribution, the bound on doc-MIA AUC at the median document size,
plus the critical-ε sensitivity table (`scripts/d1_bound.py`).

### Pillar 3 — audit floor (`vgmia.canary` + `scripts/p5_*.py`)

Single-occurrence canary fine-tunes at chosen ε, scored with the
framework's pre-registered audit signals. Output is a small table
of (canary design, ε, repetition, AUC + CI, NLL-Δ) — see Appendix D
of the paper for the schema. The framework's measurement-sensitivity
ceiling is the maximum AUC across this table.

### The triangulation

vgmia's headline output is the four-line summary:

> At the document-size distribution of corpus C (k chunks per
> document, median k̄): the linear-μ group-DP bound on doc-MIA AUC at
> k̄ is B. Our pre-registered audit measures empirical AUC A_emp
> [A_lo, A_hi]. Our framework's audit floor under single-occurrence
> calibration canaries at ε_cal is F. Triangulation: A_emp falls
> inside the floor band F, the bound is B ≫ A_emp, and the gap
> between F and B is the residual uncertainty.

This is the format we intend vgmia to produce as its release-attached
artifact.

## 7. Pre-registration discipline

The framework's audit is only interpretable if the pre-registration is
real. vgmia enforces (where possible) and recommends (where it cannot
enforce):

- The aggregator, signal, reference, and split are locked at a known
  git SHA that **predates** any inspection of the eval-side scoring
  output. The SHA is recorded in the audit's manifest.
- The robustness aggregators are scored on the same eval split but
  designated as secondary; they do not replace the pre-registered
  headline cell post-hoc.
- The bootstrap protocol (resampling level, n_bootstrap, seed) is
  fixed before scoring.
- Any change to the headline cell after the lock is documented as a
  protocol change (and resets the lock).

vgmia's `LRCalibrator` is fit on the calibration split only; the eval
split is held out from the calibrator entirely. The framework does not
support post-hoc re-fitting on the eval split.

## 8. When the framework refuses (or warns)

| Condition | Behavior |
|---|---|
| Reference cutoff < 30 days from target cutoff | Warn |
| Calibration sample size < 30 docs per side | Warn (KDE under-resolved) |
| Gap-ratio < 5 on (signal, reference) | Warn — over-correction risk |
| Gap-ratio < 2 on the headline signal | **Refuse** to designate a headline cell — require user-explicit different signal/reference, or explicit `vg_only` + content-drift covariate |
| Gap-ratio < 1 (reference effect > target effect) | **Hard refusal** |
| Tier-D oracle real-rate < 80% on N ≥ 10 spot-check | **Refuse** Tier-D as a high-confidence subset; default to Tier-B |

(In v0.1, gap-ratio refusal is not yet wired into the CLI's automated
gate; it is documented in `findings.tex` §6.1 and computed by
`scripts/p3_score.py` for manual inspection. v0.2 will gate the
headline cell on it.)

## 9. Limitations of *this* protocol (paper §8)

- Single-domain headline. The audit's headline cell is on one domain.
  Multi-domain runs use the same components unchanged (`vgmia.corpus`
  is per-domain), but the headline cell is designated post-corpus-build.
- Reference-model dependence. Cross-cutoff Llama-3 is the conservative
  choice; same-cutoff Gemma-2 reference, or no reference, raise the
  apparent AUC by conflating membership with content drift.
- Single-occurrence canary regime. The audit floor is calibrated at
  ≤ 3× repetition. Higher-repetition corpora may have a lower floor.
- Threat-model scope. Per-token analysis at canary positions, latent-
  representation probing, or extraction-targeted prompting could
  exceed the floor and the headline AUC.

These are not v0.1 bugs; they are explicit scope choices.
