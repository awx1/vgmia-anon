"""Canary calibration package for P5.

`finetune.py` runs DP-SGD fine-tunes of VaultGemma-1B at target ε on
(canary ∪ distractor) data. `validate_finetune.py` consumes the
fine-tune's `results.json` and writes `validation.json` per the schema
in `docs/p5_specification.md` §2.6.5.
"""
