"""DP fine-tune VaultGemma-1B on (canary ∪ distractor) corpus at a target ε.

Per docs/p5_specification.md §2:
  - Calibration corpus: artifacts/p1_corpus splits (NOT abstracts).
  - Canary set: artifacts/p5_canary/{canaries,controls,distractors}.parquet.
  - Opacus 1.5.4 + DP-SGD; σ computed via
    dp_accounting.TruncatedSubsampledGaussianDpEvent so per-sequence ε
    matches target (T = steps, batch_size, N = base-dataset multiplier).
  - 1 epoch over (canaries ∪ distractors). Controls are held out for the
    validator step (canary AUC vs control AUC).
  - Output: artifacts/p5_calibration/eps{N}/ containing:
      checkpoint/        - fine-tuned model weights
      results.json       - per-step loss + per-doc NLL on canary/control
      training_log.txt   - tqdm/std logs

Usage:
  # Toy: tiny batch + tiny dataset to validate pipeline end-to-end.
  python -m vgmia.canary.finetune --target-eps 8 --toy

  # Memory probe: one fwd+bwd at production config, no training, no DP.
  python -m vgmia.canary.finetune --memory-probe-only

  # Production run at ε=8 (writes to artifacts/p5_calibration/eps8/).
  python -m vgmia.canary.finetune --target-eps 8

This script is the "P5a driver" referenced in prompts/P5a_driver.md;
the toy run and memory probe gate the full sweep (P5b launches Phase A
fine-tunes only after p5_driver_status.md reports SAFE).
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from vgmia.env import load_env

log = logging.getLogger("p5_finetune")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

VG_MODEL = "google/vaultgemma-1b"
SEED = 1337


# ---------------------------------------------------------------------- #
# σ ↔ ε accounting (linear-μ via TruncatedSubsampledGaussianDpEvent)
# ---------------------------------------------------------------------- #


def sigma_for_target_eps(target_eps: float, n_steps: int, batch_size: int,
                         dataset_size: int, delta: float = 1e-5) -> float:
    """Solve for the σ that yields per-sample ε ≈ target_eps under
    Opacus' actual composition (PoissonSampledDpEvent over n_steps,
    composed via PRVAccountant). Bisection on σ.

    Why not TruncatedSubsampledGaussianDpEvent + PLDAccountant: Opacus
    1.5.4's DPDataLoader composes PoissonSampledDpEvent (verified by
    `scripts/p5_verify_bmm_noise.py` step 4.5b — Opacus' history was
    `[(σ, sample_rate, n_steps)]` with sample_rate=B/N, exactly the
    Poisson signature). Computing σ against Truncated would mismatch
    the actual training accounting and over- or under-state ε. PLD
    bisection at small sample_rate is also pathologically slow
    (>5 min per `eps_at()` call → unusable). PRV via Opacus is sub-
    second; bisection completes in ~10–20 s.

    Spec note: this supersedes docs/p5_specification.md §2 step 3's
    `dp_accounting.TruncatedSubsampledGaussianDpEvent` wording. The
    paper-facing reporting in §6 should record the accountant used
    (PRV) and the event (PoissonSampledDpEvent) to be honest about
    what the training pipeline actually composes.
    """
    from opacus.accountants import create_accountant

    sample_rate = batch_size / max(dataset_size, 1)

    def eps_at(sigma: float) -> float:
        accountant = create_accountant(mechanism="prv")
        accountant.history = [(sigma, sample_rate, n_steps)]
        return accountant.get_epsilon(delta=delta)

    lo, hi = 0.1, 50.0
    for _ in range(64):
        mid = (lo + hi) / 2
        eps_mid = eps_at(mid)
        if eps_mid > target_eps:
            lo = mid
        else:
            hi = mid
        if abs(eps_mid - target_eps) < 1e-3 or (hi - lo) < 1e-4:
            break
    sigma = (lo + hi) / 2
    log.info("σ for ε=%.3f at T=%d, batch=%d, N=%d (sample_rate=%.4g): "
             "σ=%.5f (achieved ε=%.4f, PRV/PoissonSampled)",
             target_eps, n_steps, batch_size, dataset_size, sample_rate,
             sigma, eps_at(sigma))
    return sigma


# ---------------------------------------------------------------------- #
# Data loading
# ---------------------------------------------------------------------- #


class TokenIDDataset(Dataset):
    def __init__(self, token_id_lists: list[list[int]], seq_len: int, pad_id: int):
        self.seq_len = seq_len
        self.pad_id = pad_id
        self.data = []
        for ids in token_id_lists:
            ids = list(ids)[:seq_len]
            if len(ids) < seq_len:
                ids = ids + [pad_id] * (seq_len - len(ids))
            self.data.append(torch.tensor(ids, dtype=torch.long))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def _load_canary_corpus(canary_dir: Path, n_canary: int | None,
                        n_control: int | None,
                        n_distractor: int | None,
                        seq_len: int, pad_id: int,
                        tokenizer) -> dict:
    manifest_path = canary_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    log.info("loaded canary manifest: %s",
             {k: len(v) if isinstance(v, list) else v
              for k, v in manifest.items() if k in ("canaries", "controls", "distractors")})
    out = {}
    for kind, n in (("canaries", n_canary), ("controls", n_control),
                    ("distractors", n_distractor)):
        path = canary_dir / f"{kind}.parquet"
        if not path.exists():
            log.warning("missing %s; skipping", path)
            out[kind] = TokenIDDataset([], seq_len, pad_id)
            continue
        df = pd.read_parquet(path)
        if n is not None:
            df = df.head(n)
        if "token_ids" in df.columns:
            id_lists = [list(t) for t in df["token_ids"].tolist()]
        else:
            id_lists = [tokenizer(t, add_special_tokens=False)["input_ids"]
                        for t in df["text"].tolist()]
        out[kind] = TokenIDDataset(id_lists, seq_len, pad_id)
        log.info("%s: %d docs", kind, len(out[kind]))
    return out


# ---------------------------------------------------------------------- #
# Per-doc NLL (for canary vs control AUC by validator)
# ---------------------------------------------------------------------- #


@torch.inference_mode()
def per_doc_nll(model, tokenizer, dataset: TokenIDDataset, device, batch_size: int = 4,
                use_autocast_bf16: bool = True) -> list[float]:
    nlls = []
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
    for i in range(0, len(dataset), batch_size):
        batch = torch.stack([dataset[j] for j in range(i, min(i + batch_size, len(dataset)))])
        batch = batch.to(device)
        ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) \
            if use_autocast_bf16 else torch.autocast(device_type="cuda", enabled=False)
        with ctx:
            out = model(input_ids=batch, return_dict=True)
            logits = out.logits  # [B, T, V]
        # NLL math in fp32 outside autocast for numerical stability.
        shift_logits = logits[..., :-1, :].float().contiguous()
        shift_labels = batch[..., 1:].contiguous()
        mask = (shift_labels != pad_id).float()
        loss = F.cross_entropy(shift_logits.transpose(1, 2), shift_labels, reduction="none")
        per_doc = (loss * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        nlls.extend(per_doc.cpu().tolist())
    return nlls


# ---------------------------------------------------------------------- #
# Memory probe
# ---------------------------------------------------------------------- #


def memory_probe(batch_size: int, seq_len: int, device: str = "cuda:0",
                  use_autocast_bf16: bool = True,
                  with_opacus: bool = False,
                  physical_batch_size: int | None = None) -> dict:
    """Run one fwd+bwd at production config, return peak memory.

    use_autocast_bf16=True wraps forward in torch.autocast(bf16); master
    weights stay fp32. with_opacus=True engages a real DPOptimizer
    + BatchMemoryManager loop at the given physical_batch_size; this
    measures the actual production memory footprint, not just the
    bare-LM forward+backward."""
    log.info("memory probe: batch=%d seq=%d autocast_bf16=%s opacus=%s",
             batch_size, seq_len, use_autocast_bf16, with_opacus)
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    tok = AutoTokenizer.from_pretrained(VG_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        VG_MODEL, torch_dtype=torch.float32, device_map=device,
    )
    model.train()
    pad_id = tok.pad_token_id or tok.eos_token_id
    fake = torch.randint(0, tok.vocab_size, (batch_size, seq_len),
                         dtype=torch.long, device=device)
    fake[fake == pad_id] = (pad_id + 1) % tok.vocab_size

    ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) \
        if use_autocast_bf16 else torch.autocast(device_type="cuda", enabled=False)

    if not with_opacus:
        with ctx:
            out = model(input_ids=fake, labels=fake, return_dict=True)
        out.loss.backward()
    else:
        from opacus import PrivacyEngine
        from opacus.utils.batch_memory_manager import BatchMemoryManager
        # Build a one-batch fake DataLoader for the Opacus path
        ds = torch.utils.data.TensorDataset(fake)
        dl = torch.utils.data.DataLoader(ds, batch_size=batch_size)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-5)
        engine = PrivacyEngine()
        model, opt, dl = engine.make_private(
            module=model, optimizer=opt, data_loader=dl,
            noise_multiplier=0.6143, max_grad_norm=1.0,
        )
        phys = physical_batch_size or max(1, batch_size // 2)
        with BatchMemoryManager(data_loader=dl, max_physical_batch_size=phys,
                                  optimizer=opt) as mem_loader:
            for (batch,) in mem_loader:
                with ctx:
                    out = model(input_ids=batch, labels=batch, return_dict=True)
                out.loss.backward()
                opt.step()
                opt.zero_grad()
                break  # one logical step is all we need for the probe
    peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
    res = {
        "batch_size": batch_size, "seq_len": seq_len,
        "peak_gb": round(peak, 3),
        "use_autocast_bf16": use_autocast_bf16,
        "with_opacus": with_opacus,
        "physical_batch_size": physical_batch_size,
    }
    log.info("memory probe peak: %.2f GB", peak)
    del model
    torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------------- #
# Driver
# ---------------------------------------------------------------------- #


def main() -> int:
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-eps", type=float, default=8.0)
    ap.add_argument("--canary-dir", type=Path,
                    default=Path("artifacts/p5_canary"))
    ap.add_argument("--out-dir", type=Path,
                    default=Path("artifacts/p5_calibration"))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--learning-rate", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--n-canary", type=int, default=None)
    ap.add_argument("--n-control", type=int, default=None)
    ap.add_argument("--n-distractor", type=int, default=None)
    ap.add_argument("--canary-repeat", type=int, default=1,
                    help="Number of times each canary appears in the training "
                          "set. The audit (post-finetune NLL on canaries) is "
                          "still computed on the unique canary set, so AUC "
                          "reflects per-canary memorization; only the "
                          "training-side multiplicity changes.")
    ap.add_argument("--n-base-dataset", type=int, default=int(7 * 13_000_000_000 / 1024),
                    help="N for TruncatedSubsampledGaussianDpEvent (default = 7×base-dataset / 1024).")
    ap.add_argument("--sigma-override", type=float, default=None,
                    help="Skip the σ-vs-ε bisection (PLD can be slow at very low "
                          "sampling probability) and use this σ directly. The toy "
                          "run uses 0.6143 (VaultGemma's production σ); production "
                          "calibration runs leave this unset to compute σ for the "
                          "target ε.")
    ap.add_argument("--physical-batch-size", type=int, default=None,
                    help="If set and < batch_size, wrap the train loader in "
                          "opacus BatchMemoryManager with this physical micro-"
                          "batch size. Logical batch (--batch-size) drives DP "
                          "accounting; physical splits memory. Default: no BMM "
                          "(physical = batch_size).")
    ap.add_argument("--autocast-bf16", action="store_true",
                    help="Wrap forward pass in torch.autocast(bf16); master "
                          "weights + backward + noise + optimizer step stay fp32. "
                          "Per the published norm (Anil 2022 / Yu 2022 / "
                          "VaultGemma 2025) and the Meta Opacus blog 2024.")
    ap.add_argument("--memory-probe-with-opacus", action="store_true",
                    help="With --memory-probe-only: engage Opacus + BMM in the "
                          "probe to measure the actual production memory footprint "
                          "(not just bare LM fwd+bwd).")
    ap.add_argument("--toy", action="store_true",
                    help="Toy mode: 10/10/20 docs, batch=2, seq=512, no Opacus.")
    ap.add_argument("--memory-probe-only", action="store_true",
                    help="One fwd+bwd at production config, no training. Writes "
                          "artifacts/p5_calibration/memory_probe.json and exits.")
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    if args.memory_probe_only:
        out = memory_probe(
            args.batch_size, args.seq_len, args.device,
            use_autocast_bf16=args.autocast_bf16,
            with_opacus=args.memory_probe_with_opacus,
            physical_batch_size=args.physical_batch_size,
        )
        args.out_dir.mkdir(parents=True, exist_ok=True)
        # Filename encodes the config so multiple probes don't overwrite.
        tag = f"b{args.batch_size}_s{args.seq_len}"
        if args.autocast_bf16:
            tag += "_bf16"
        if args.memory_probe_with_opacus:
            tag += f"_opacus_p{args.physical_batch_size or args.batch_size}"
        (args.out_dir / f"memory_probe_{tag}.json").write_text(json.dumps(out, indent=2))
        # Also write the canonical filename for backward compat.
        (args.out_dir / "memory_probe.json").write_text(json.dumps(out, indent=2))
        log.info("wrote %s/memory_probe_%s.json", args.out_dir, tag)
        return 0

    if args.toy:
        args.batch_size = 2
        args.seq_len = 512
        args.n_canary = args.n_canary or 10
        args.n_control = args.n_control or 10
        args.n_distractor = args.n_distractor or 20
        log.info("TOY MODE: batch=%d seq=%d n=(%d/%d/%d)",
                 args.batch_size, args.seq_len, args.n_canary,
                 args.n_control, args.n_distractor)

    # Output dir
    eps_tag = f"eps{int(args.target_eps)}"
    eps_dir = args.out_dir / eps_tag
    eps_dir.mkdir(parents=True, exist_ok=True)
    log.info("output dir: %s", eps_dir)

    # Tokenizer + base model
    tok = AutoTokenizer.from_pretrained(VG_MODEL)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    log.info("loading base model %s in bf16…", VG_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        VG_MODEL, torch_dtype=torch.float32, device_map=args.device,
    )

    # Data
    splits = _load_canary_corpus(args.canary_dir, args.n_canary, args.n_control,
                                  args.n_distractor, args.seq_len, tok.pad_token_id, tok)
    canary_train_ds = splits["canaries"]
    if args.canary_repeat > 1:
        canary_train_ds = torch.utils.data.ConcatDataset(
            [splits["canaries"]] * args.canary_repeat
        )
        log.info("canary_repeat=%d: train sees each canary %dx (%d unique × %d = %d rows)",
                 args.canary_repeat, args.canary_repeat,
                 len(splits["canaries"]), args.canary_repeat,
                 len(canary_train_ds))
    train_ds = torch.utils.data.ConcatDataset([canary_train_ds, splits["distractors"]])
    if len(train_ds) == 0:
        log.error("training dataset is empty — check canary corpus")
        return 2
    log.info("train: %d (= canaries %d + distractors %d), control held out (%d)",
             len(train_ds), len(splits["canaries"]), len(splits["distractors"]),
             len(splits["controls"]))

    # Baseline NLL on canary + control (before fine-tune)
    log.info("computing baseline canary NLL …")
    model.eval()
    base_canary_nll = per_doc_nll(model, tok, splits["canaries"], args.device)
    base_control_nll = per_doc_nll(model, tok, splits["controls"], args.device)
    log.info("baseline canary NLL mean=%.4f, control NLL mean=%.4f",
             np.mean(base_canary_nll) if base_canary_nll else float('nan'),
             np.mean(base_control_nll) if base_control_nll else float('nan'))

    # Optimizer setup. In toy mode skip Opacus; in production wrap with PrivacyEngine.
    # Opacus requires the module to be in training mode before make_private().
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                               drop_last=True)
    n_steps = max(1, len(train_loader) * args.epochs)
    log.info("steps/epoch=%d total_steps=%d", len(train_loader), n_steps)

    sigma = None
    if not args.toy:
        if args.sigma_override is not None:
            sigma = args.sigma_override
            log.info("σ-override: using σ=%.5f (skipping ε-vs-σ bisection)", sigma)
        else:
            sigma = sigma_for_target_eps(args.target_eps, n_steps, args.batch_size,
                                          args.n_base_dataset)
        try:
            from opacus import PrivacyEngine
            engine = PrivacyEngine()
            model, optimizer, train_loader = engine.make_private(
                module=model, optimizer=optimizer, data_loader=train_loader,
                noise_multiplier=sigma, max_grad_norm=1.0,
            )
            log.info("wrapped with Opacus PrivacyEngine (σ=%.5f)", sigma)
        except ImportError:
            log.error("opacus not installed; cannot run production fine-tune")
            return 3
    else:
        log.warning("toy mode: skipping Opacus (validates model + data path only)")

    # Train loop. With Opacus + BatchMemoryManager: physical micro-batches
    # accumulate per-sample grads inside one logical batch; optimizer.step()
    # only fires on logical-batch boundaries (the BMM context wraps the
    # DPOptimizer so the skip-step logic gates noise injection until then).
    # autocast(bf16) wraps just the forward pass; backward + optimizer step
    # run in fp32 (master weights and noise both fp32) per Anil 2022 / Yu
    # 2022 / VaultGemma 2025 (cited in reports/p5_workaround_literature.md).
    model.train()
    losses: list[float] = []
    t0 = time.time()
    use_bmm = (not args.toy) and (args.physical_batch_size is not None) and \
              (args.physical_batch_size < args.batch_size)
    use_autocast = args.autocast_bf16

    def _train_step(step_idx: int, batch) -> float | None:
        # Opacus' DPDataLoader uses Poisson subsampling: each iteration
        # samples each doc independently with prob = batch/N. When zero
        # docs are sampled, Opacus' `wrap_collate_with_empty` returns a
        # *list* of zero-shape tensors (one per dataset feature), e.g.
        # `[torch.zeros((0, seq_len), dtype=long)]` — NOT a stacked
        # tensor and NOT an empty list. Skip these iterations:
        # BMM/DPOptimizer internal counters advance via the for-loop,
        # and calling backward+step without any per-sample grads
        # populated would crash inside DPOptimizer.clip_and_accumulate.
        if isinstance(batch, torch.Tensor):
            if batch.numel() == 0:
                return None
        elif isinstance(batch, (list, tuple)):
            if len(batch) == 0 or all(
                isinstance(x, torch.Tensor) and x.numel() == 0 for x in batch
            ):
                return None
            # Defensive: if it's a non-trivial list, log once and skip
            # rather than crash. Production never hits this path.
            log.warning("step %d: unexpected non-tensor batch type=%s; "
                        "skipping (treating as empty)", step_idx, type(batch).__name__)
            return None
        batch = batch.to(args.device)
        ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) \
            if use_autocast else torch.autocast(device_type="cuda", enabled=False)
        with ctx:
            out = model(input_ids=batch, labels=batch, return_dict=True)
        loss = out.loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return float(loss.item())

    if use_bmm:
        from opacus.utils.batch_memory_manager import BatchMemoryManager
        log.info("BatchMemoryManager: logical_batch=%d physical_batch=%d",
                 args.batch_size, args.physical_batch_size)
        n_skipped_empty = 0
        for epoch in range(args.epochs):
            with BatchMemoryManager(
                data_loader=train_loader,
                max_physical_batch_size=args.physical_batch_size,
                optimizer=optimizer,
            ) as mem_loader:
                for step, batch in enumerate(mem_loader):
                    L = _train_step(step, batch)
                    if L is None:
                        n_skipped_empty += 1
                        continue
                    losses.append(L)
                    if step % max(1, n_steps // 20) == 0:
                        log.info("epoch %d step %d (logical) loss=%.4f", epoch, step, L)
        if n_skipped_empty:
            log.info("skipped %d empty Poisson micro-batches over training",
                     n_skipped_empty)
    else:
        for epoch in range(args.epochs):
            for step, batch in enumerate(train_loader):
                L = _train_step(step, batch)
                if L is None:
                    continue
                losses.append(L)
                if step % max(1, n_steps // 20) == 0:
                    log.info("epoch %d step %d/%d loss=%.4f", epoch, step,
                             len(train_loader), L)
    wall = time.time() - t0
    log.info("training wall: %.1f s, final loss=%.4f", wall, losses[-1] if losses else float('nan'))

    # Save fine-tuned weights (skip the Opacus wrapping during save)
    save_model = model._module if hasattr(model, "_module") else model
    log.info("saving fine-tuned weights to %s/checkpoint", eps_dir)
    save_model.save_pretrained(eps_dir / "checkpoint")
    tok.save_pretrained(eps_dir / "checkpoint")

    # Post-finetune NLL on canary + control
    log.info("computing post-finetune canary/control NLL …")
    save_model.eval()
    post_canary_nll = per_doc_nll(save_model, tok, splits["canaries"], args.device)
    post_control_nll = per_doc_nll(save_model, tok, splits["controls"], args.device)

    # Write results.json (consumed by validator)
    results = {
        "target_eps_per_sequence": args.target_eps,
        "sigma_used": sigma,
        "n_steps": n_steps,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "n_base_dataset": args.n_base_dataset,
        "training_loss_per_step": losses,
        "wall_seconds_finetune": wall,
        "n_canary": len(splits["canaries"]),
        "n_control": len(splits["controls"]),
        "n_distractor": len(splits["distractors"]),
        "baseline_canary_nll_mean": float(np.mean(base_canary_nll)) if base_canary_nll else None,
        "baseline_control_nll_mean": float(np.mean(base_control_nll)) if base_control_nll else None,
        "post_canary_nll_mean": float(np.mean(post_canary_nll)) if post_canary_nll else None,
        "post_control_nll_mean": float(np.mean(post_control_nll)) if post_control_nll else None,
        "baseline_canary_nll": base_canary_nll,
        "baseline_control_nll": base_control_nll,
        "post_canary_nll": post_canary_nll,
        "post_control_nll": post_control_nll,
        "toy": args.toy,
    }
    (eps_dir / "results.json").write_text(json.dumps(results, indent=2))
    log.info("wrote %s/results.json", eps_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
