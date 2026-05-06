# Quickstart — 5 minutes from zero to a bound, an audit, and a floor

This walks through the three calculations vgmia is designed to produce,
on a tiny synthetic corpus that runs on CPU in under a minute. After
this, see [`audit_protocol.md`](audit_protocol.md) for the full
methodological contract or
[`examples/vaultgemma_audit/`](../examples/vaultgemma_audit/) for the
real run against VaultGemma-1B.

> **CLI flag note (v0.1.1+).** Subcommands below mirror the
> `scripts/p*.py` driver flags exactly. If you came from v0.1.0 docs:
> use `--out-dir` (not `--out`), `--config` is repeatable on
> `build-corpus` and `extract-signals`, `audit` takes `--prereg` /
> `--base-config` / `--signals-dir` / `--corpus-dir` / `--out-dir`,
> and `extract-signals --model` takes a registry key
> (`vaultgemma` or `gemma2_2b`), not a Hugging Face ID.

## Install

```bash
git clone <REPO_URL>
cd vgmia
pip install -e .
```

## Step 1 — the accounting bound (no model needed)

The released per-sequence ε does not bound a document-level adversary.
Compute the linear-μ group-DP AUC bound at the released noise multiplier:

```bash
vgmia compute-bound --sigma 0.6143 --k 20
```

```
sigma           = 0.6143
per-seq eps     = 1.913563
per-seq mu      = 0.317673
AUC bound (k=20) = 0.999255
```

So at typical document size (k = 20 chunks), an AUC up to 0.9993 is
permitted by the released DP guarantee. For different (sigma, k):

```python
from vgmia.bounds import linear_mu_group_auc_bound

for k in (5, 11, 20, 50):
    eps_seq, mu, auc_bound = linear_mu_group_auc_bound(sigma=0.6143, k=k)
    print(f"k={k:2d}  AUC bound = {auc_bound:.4f}")
# k= 5  AUC bound = 0.7935
# k=11  AUC bound = 0.9614
# k=20  AUC bound = 0.9993
# k=50  AUC bound = 1.0000
```

The bound is informationless (≥ 0.95) at k ≥ 11 chunks per document.

## Step 2 — score a document-level audit (no GPU needed)

For a real release you'd run `vgmia extract-signals` first; here we
fake the per-chunk signals so the example fits in a laptop minute.

```python
import numpy as np
from vgmia.audit     import headline_cell
from vgmia.calibrate import LRCalibrator

rng = np.random.default_rng(0)

# Pretend we extracted chunk-level signals for 20 calibration docs and
# 40 eval docs (20 member, 20 non-member). Members have a mild offset.
def fake_doc(n_chunks: int, member: bool) -> np.ndarray:
    sig = rng.normal(loc=(0.05 if member else 0.0), scale=1.0, size=n_chunks)
    return sig

cal_member    = np.concatenate([fake_doc(rng.integers(8, 25), True)  for _ in range(10)])
cal_nonmember = np.concatenate([fake_doc(rng.integers(8, 25), False) for _ in range(10)])
calibrator    = LRCalibrator(member=cal_member, nonmember=cal_nonmember)

eval_member    = {f"m{i}":  fake_doc(rng.integers(8, 25), True)  for i in range(20)}
eval_nonmember = {f"nm{i}": fake_doc(rng.integers(8, 25), False) for i in range(20)}

report = headline_cell(
    eval_member, eval_nonmember,
    aggregator="lr_test",
    calibrator=calibrator,
    signal="toy_signal",
    reference="toy_reference",
    n_bootstrap=1000,
)
print(report.to_dict())
```

You should see `auc` lift modestly above 0.5 (the calibrator inherits
the same offset distribution it was fit on). Try setting `loc=0.0` for
members in the eval split and watch the AUC drop to chance.

## Step 3 — the audit floor (one canary fine-tune)

The audit floor diagnoses what your audit signals would register if
the model had known, single-occurrence document-level memorization at a
chosen ε. The full diagnostic requires a GPU and a calibration run; the
shape of the analysis is:

```bash
vgmia calibrate \
    --n-canary 50 --n-control 50 --n-distractor 25 \
    --out-dir artifacts/calibrate_toy \
    --p1-corpus artifacts/p1_corpus \
    --quick                       # tiny test mode for CPU smoke
```

The output of the calibration is a per-(canary-design, ε) AUC. If your
framework's audit signals can't recover AUC > 0.6 even on a known-
memorized canary at ε ∈ {8, 64}, you have an audit-floor problem; report
it as such (your headline AUC may be inside that floor band).

## What's next

- For the methodological contract — what's audited, what isn't, what
  the calibrator/bound assume — see [`audit_protocol.md`](audit_protocol.md).
- For the per-function API reference — see [`api.md`](api.md).
- For adding a new domain or signal — see [`extending.md`](extending.md).
- For the full VaultGemma-1B reproduction — see
  [`examples/vaultgemma_audit/`](../examples/vaultgemma_audit/).
