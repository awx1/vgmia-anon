# Extending vgmia

How to add a new domain, signal, reference model, or aggregator. Each
recipe ends with a checklist; if your extension passes it, the headline
cell semantics carry over without modification.

---

## Adding a new domain

vgmia's corpus subpackage has one file per domain
(`vgmia.corpus.arxiv`, `.github`, `.wiki`, `.c4`). A new domain needs:

1. **A fetcher pair.** Public API: `fetch_members(cutoff_iso, ...)`
   and `fetch_nonmembers(cutoff_iso, ...)`. Each yields documents of
   the type `vgmia.corpus.types.Document` (`doc_id, text, source,
   created_at, ...`).
2. **A date-cutoff filter.** Reject candidates whose `created_at`
   falls inside the buffer window around the target's cutoff. Use
   `vgmia.corpus.dates.in_buffer`.
3. **A length matcher.** Match the per-domain length distribution to
   the rest of the corpus. Use `vgmia.corpus.filter.balance_by_length`.
4. **A driver hook.** Add the domain to the fetch dispatch in
   `scripts/p1_build_corpus.py` and to the YAML config schema in
   `configs/corpus_*.yaml`.

### Checklist

- [ ] `fetch_members` and `fetch_nonmembers` both yield strictly
      pre/post-cutoff documents.
- [ ] Member and non-member length distributions are within KS = 0.10
      (verify via `vgmia.corpus.filter.ks_statistic`).
- [ ] Domain is added to the corpus build YAML schema.
- [ ] The new domain works under all four robustness aggregators (no
      domain-specific aggregator hacks).
- [ ] Signals run unchanged (chunking is per-domain via the corpus
      tokenizer, but signals are domain-agnostic).

---

## Adding a new signal

vgmia signals all share the `(input_ids, logits) -> per-chunk scalar`
shape. A new signal is a function with the same signature.

1. **Implement.** Add to `src/vgmia/signals.py`. Document the sign
   convention (member-like = ?), units, and the reduction.
2. **Wire to the runner.** In `src/vgmia/runner.py`, add the new
   signal column to `SCALAR_COLS_FULL` (and `SCALAR_COLS_REF` if it
   needs a reference variant).
3. **Add a sign factor.** In `scripts/p3_score.py`, add the
   `SIGNAL_DIRECTION` entry (+1 if higher = member-like, −1 if lower).
   Aggregators use this factor when scoring.
4. **Add a calibrator config.** If the signal's distribution is
   degenerate on some corpus regimes, document when the
   `LRCalibrator` will refuse.

### Checklist

- [ ] The signal has a single sign convention across all corpus regimes.
- [ ] The KDE LR calibrator can fit on a 30-doc calibration split
      without raising.
- [ ] A unit test in `tests/test_signals.py` exercises the signal on
      ≥ 1 toy chunk.
- [ ] Document at `docs/api.md` (signal table).

If the signal is a vocab-normalized variant (Min-K%++ class), explicitly
test on a high-entropy synthetic canary corpus before pre-registering;
see §6.4 of the paper for the inversion failure mode that motivates
this gate.

---

## Adding a new reference model

vgmia uses a single reference per (target, signal) cell. Adding a new
reference is a config change plus a signal-extraction run:

1. **Pick the reference.** It must have either a strictly later cutoff
   than the target (cross-cutoff, conservative — recommended) or a
   matched cutoff with similar training corpus (same-cutoff, removes
   content drift but adds correlated error).
2. **Run signal extraction.** `vgmia extract-signals --model
   <ref-hf-id> --chunks <chunks.parquet> --out artifacts/p2_signals_<ref>`.
3. **Compute the gap-ratio.** Before designating a (signal, reference)
   cell as headline, compute `gap_ratio` on a held-out non-member
   slice (see `findings.tex` §6.1 for the formula and decision rule).
4. **Re-run scoring.** Add the new reference to
   `configs/score_headline.yaml` and re-run `vgmia audit`. The
   pre-registration discipline still applies — only one of the
   reference cells gets to be headline.

### Checklist

- [ ] Reference cutoff has ≥ 30-day buffer from target cutoff.
- [ ] Reference model size is within 0.5×–4× of the target.
- [ ] Gap-ratio ≥ 5 on the headline (signal, reference) cell, or the
      cell is reported as secondary not headline.
- [ ] Robustness vs. the original reference is reported as Appendix C.

---

## Adding a new aggregator

A non-LR aggregator is just `np.ndarray -> float`. To add it to the
public API:

1. **Implement.** Add `agg_<name>` to `src/vgmia/aggregate.py`.
2. **Register.** Add the entry to `aggregate.NON_LR_AGGREGATORS` and
   the name to `audit.ALL_AGGREGATOR_NAMES`.
3. **Test.** Unit test in `tests/test_p3.py` on a small synthetic
   chunk vector (cover the ≥ 0 / ≤ 0 / NaN-handling edge cases).
4. **Document.** Add a row to the aggregator section in `docs/api.md`.
5. **Score in the robustness grid.** The aggregator will be reported
   automatically in `headline_cell`'s output and in `scripts/p3_score.py`'s
   robustness table.

### Checklist

- [ ] Aggregator is a pure function on a 1-D array, returns a scalar.
- [ ] NaN behavior is documented (e.g., `geometric_mean` returns NaN
      on non-positive inputs).
- [ ] Aggregator is sign-aware (the chunk-level signals are
      sign-corrected by the runner; aggregators do not re-flip).

LR-test-class aggregators (calibrator-dependent) live in
`vgmia.calibrate`; adding one of those is a calibrator subclass plus
the wiring above.

---

## Adding a new accountant

vgmia's bound-computation path (`vgmia.bounds`) uses Google's
`dp_accounting` for the per-sequence ε derivation. Adding a different
accountant (PRV, RDP-direct, custom analytic) means:

1. **Implement** the equivalent of `per_sequence_eps_via_truncated`
   for your accountant.
2. **Verify against the released ε.** Run the new accountant against
   the target's released `(σ, batch, t, δ)` and reproduce the released
   per-sequence ε to within numerical tolerance.
3. **Document the accountant choice.** The choice is part of the
   audit's reproducibility manifest; downstream consumers of the bound
   curve need to know which accountant produced it.

The framework supports two accountants in v0.1: PLD (matches what
Google's VaultGemma paper used) and PRVAccountant (matches what
Opacus composes for the calibration runs). They produce numerically
consistent ε values for the parameter ranges we tested; see
`scripts/p5_verify_bmm_noise.py` for the cross-check.

### Checklist

- [ ] Accountant reproduces the released `(σ, ε, δ)` to ≤ 1e-3
      relative error.
- [ ] The bound curve under the new accountant matches the bound
      curve under PLD on a 5-point sweep over k.
- [ ] Manifest records which accountant was used.

---

## When something doesn't fit

If your extension doesn't fit one of the recipes above — a non-
log-likelihood signal class (e.g., latent-representation probing), a
non-document threat model (e.g., per-token), or a non-DP accountant —
the framework's pillar-2 bound and pillar-3 floor may not be
interpretable for your case. File an issue describing the extension
and the threat model; the maintainers can advise on whether the
audit-floor diagnostic carries over or whether a new diagnostic is
needed.
