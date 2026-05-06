#!/usr/bin/env bash
# End-to-end reproduction of the VaultGemma-1B headline AUC.
# See README.md for hardware requirements (~1 A100-80GB, ~4 hr).

set -euo pipefail

cd "$(dirname "$0")/../.."   # cd to repo root

# Sanity: required env vars / tools
command -v vgmia >/dev/null || { echo "vgmia CLI not found; pip install -e . first" >&2; exit 1; }
[ -n "${HF_TOKEN:-}" ] || { echo "warning: HF_TOKEN not set; gated models will fail" >&2; }

ART="artifacts"
mkdir -p "$ART"

echo "==> 1/6 build-corpus (arxiv headline)"
vgmia build-corpus \
    --config configs/corpus_arxiv_headline.yaml \
    --out-dir "$ART" \
    --sources arxiv

echo "==> 2/6 extract-signals (vaultgemma)"
vgmia extract-signals \
    --model vaultgemma \
    --config configs/base.yaml \
    --corpus-dir "$ART/p1_corpus" \
    --out-dir "$ART/p2_signals"

echo "==> 3/6 extract-signals (gemma2_2b same-cutoff reference)"
vgmia extract-signals \
    --model gemma2_2b \
    --config configs/base.yaml \
    --corpus-dir "$ART/p1_corpus" \
    --out-dir "$ART/p2_signals"

# The headline cell uses Llama-3-8B as a CROSS-cutoff reference. The
# Llama-3 extraction lives in two helper scripts (different tokenizer
# means a separate path); they will gain a CLI subcommand in v0.2.
# For v0.1.1 we invoke them directly:
echo "==> 4/6 extract Llama-3-8B nll_mean (cross-cutoff reference; direct script)"
python scripts/p2_6_cross_cutoff.py \
    --signals-dir "$ART/p2_signals" \
    --corpus-dir  "$ART/p1_corpus" \
    --out-dir     "$ART/p2_6_cross_cutoff" \
    --ref-model   meta-llama/Meta-Llama-3-8B

echo "==> 5/6 extend Llama-3-8B with min_k_pct_plus_20 (direct script)"
python scripts/p3_0_extend_refs.py \
    --corpus-dir "$ART/p1_corpus" \
    --out-dir    "$ART/p2_signals/llama3_8b" \
    --ref-model  meta-llama/Meta-Llama-3-8B

echo "==> 6/6 audit (headline + robustness)"
vgmia audit \
    --signals-dir    "$ART/p2_signals" \
    --corpus-dir     "$ART/p1_corpus" \
    --out-dir        "$ART/p3_scores" \
    --prereg         configs/score_headline.yaml \
    --base-config    configs/base.yaml \
    --membership-tier B

echo "==> bound: compute group-DP at k=20"
vgmia compute-bound --sigma 0.6143 --k 20 --out "$ART/d1_bound.json"

echo
echo "==> Reproduction complete."
echo "    Headline cell:     $ART/p3_scores/headline.json"
echo "    Group-DP bound:    $ART/d1_bound.json"
echo
echo "Expected headline:"
echo "  auc           = 0.576 [0.534, 0.619]"
echo "  tpr@fpr=1%    = 0.006"
echo "  tpr@fpr=10%   = 0.141"
echo "  n_m, n_nm     = 347, 347"
