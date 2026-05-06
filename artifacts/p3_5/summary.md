# P3.5 summary — gap characterization and bound sensitivity

## Headline numbers (Panel A, k ∈ [1, 25])

The Ganesh-2024 group-DP bound on doc-level MI AUC for VaultGemma
(σ = 0.6143, ε per sequence = 2.0) is *informative* (≤ 0.95) only
for k ≤ 8.0 chunks. Above that the bound is vacuous: it permits
attack AUC up to 1.0, which any adversary trivially satisfies.

The empirical doc-MI attack (D2 — vg − llama3, mean aggregator) sits at
AUC ≈ 0.7–0.8 across k ∈ [5, 32]. In the informative-bound regime
(k ≲ 8.0) the empirical curve and the bound are within 0.10 of
each other; the bound is meaningful but loose. Above k = 8 the bound
gives no constraint, and the empirical AUC is the only quantitative
characterization available.

## Sensitivity (Panel B)

To make the bound *informative* (AUC ≤ 0.70) at typical
document sizes, VaultGemma would need to be trained at a substantially
lower per-sequence ε:

| k | current AUC bound at ε = 2.0 | ε needed for AUC ≤ 0.70 | corresponding σ |
|---|------:|------:|------:|
| 5  | 0.877 | 0.870 | 0.651 |
| 10 | 0.988 | 0.422 | 0.674 |
| 20 | 1.000 | 0.207 | 0.702 |
| 50 | 1.000 | 0.081 | 0.738 |

The bound is informative (AUC ≤ 0.70) at typical document
size k = 20 only if per-sequence ε drops from 2.0 to **0.207**,
requiring noise multiplier σ ≈ **0.702** (vs. the
trained σ = 0.6143, a 1.14× increase).

## Paper-facing claim

> The released privacy guarantee is informative for adversaries operating
> at the per-sequence granularity but uninformative for adversaries
> aggregating across the ~20 sequences that constitute a typical document.
> Closing that gap by tightening the released ε would require ~1.1× more
> noise than VaultGemma was trained with — a utility cost large enough
> that empirical document-level audits (Pillar 3) are the practical path
> to bounding the per-document attack surface.
