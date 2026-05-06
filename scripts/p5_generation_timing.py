"""5-minute timing diagnostic for Gemma-2-2B generation throughput.

Goal: determine whether the v2 canary generator's apparent slowness was
a misconfiguration (e.g. CPU fallback, missing inference_mode, slow
attention path) or genuinely the cost of HF's single-stream
generate() loop on this hardware.

Loads google/gemma-2-2b explicitly onto cuda:0, confirms model device,
then runs three timing measurements:
  1. Model-load wall.
  2. Time-to-first-token (TTFT): one decode step from the prompt.
  3. Full 1024-token generate() with do_sample=True (no min_new_tokens).

Reports tokens/sec separately for the full-pass and the
TTFT-amortized decode rate. Pushes results to
reports/p5_generation_timing.md.

Pass criterion (per user's 2026-04-30 message): tokens/sec ≥ 20 on
A100. If below, surface for decision before pivoting away from
LM-generated canaries.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

GEN_MODEL = "google/gemma-2-2b"
PROMPT = ("Write a detailed academic paper introduction (about 800 words) "
          "on the topic: novel neural networks.\n\n"
          "Introduction:\n\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-tokens", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=1,
                    help="Number of sequences generated in parallel. "
                          "1 reproduces the original single-stream test; "
                          ">=8 saturates the GPU and is the 'fix' we try if "
                          "single-stream is below threshold.")
    ap.add_argument("--out-md", type=Path,
                    default=Path("reports/p5_generation_timing.md"))
    args = ap.parse_args()

    info = {}
    info["cuda_available"] = bool(torch.cuda.is_available())
    info["cuda_device_count"] = int(torch.cuda.device_count())
    if torch.cuda.is_available():
        info["cuda_device_name"] = torch.cuda.get_device_name(0)
        info["cuda_capability"] = list(torch.cuda.get_device_capability(0))
    info["torch_version"] = torch.__version__

    print(f"[timing] cuda_available={info['cuda_available']} "
          f"device_count={info['cuda_device_count']} "
          f"name={info.get('cuda_device_name', '?')}")
    print(f"[timing] torch={info['torch_version']}")

    # Load
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(GEN_MODEL)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        GEN_MODEL, torch_dtype=torch.bfloat16, device_map="cuda:0",
    )
    model.eval()
    info["load_seconds"] = time.time() - t0
    first_param = next(model.parameters())
    info["model_device"] = str(first_param.device)
    info["model_dtype"] = str(first_param.dtype)
    info["attn_impl"] = getattr(model.config, "_attn_implementation", "unknown")
    print(f"[timing] load: {info['load_seconds']:.1f}s")
    print(f"[timing] model.device={info['model_device']} "
          f"dtype={info['model_dtype']} attn={info['attn_impl']}")
    if "cuda" not in info["model_device"]:
        raise SystemExit(f"FAIL: model not on CUDA (device={info['model_device']})")

    # Tokenize prompt and confirm tensors are on the right device.
    # For batched runs, replicate the same prompt across the batch
    # so we measure raw throughput; in production we would use
    # different prompts per row.
    if args.batch_size == 1:
        inputs = tok(PROMPT, return_tensors="pt").to(first_param.device)
    else:
        prompts = [PROMPT] * args.batch_size
        # Left-padding so all sequences share an aligned start for
        # decoding under HF generate.
        tok.padding_side = "left"
        inputs = tok(prompts, return_tensors="pt", padding=True).to(first_param.device)
    info["batch_size"] = int(args.batch_size)
    info["prompt_tokens"] = int(inputs.input_ids.shape[1])
    info["input_device"] = str(inputs.input_ids.device)
    print(f"[timing] batch={args.batch_size}  prompt={info['prompt_tokens']} toks  "
          f"input_device={info['input_device']}")

    # Warm-up: small generate to JIT the kernels.
    print(f"[timing] warm-up (4 tokens, greedy)…")
    with torch.inference_mode():
        _ = model.generate(
            **inputs, max_new_tokens=4, do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    # TTFT: 1 token sampled
    print(f"[timing] TTFT (1 token sampled)…")
    torch.manual_seed(0)
    t0 = time.time()
    with torch.inference_mode():
        _ = model.generate(
            **inputs, max_new_tokens=1, do_sample=True,
            temperature=0.85, top_p=0.92,
            pad_token_id=tok.eos_token_id,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    info["ttft_seconds"] = time.time() - t0
    print(f"[timing] TTFT: {info['ttft_seconds']*1000:.1f}ms")

    # Full 1024-token generate
    print(f"[timing] full generate ({args.target_tokens} tokens)…")
    torch.manual_seed(42)
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(
            **inputs, max_new_tokens=args.target_tokens, do_sample=True,
            temperature=0.85, top_p=0.92,
            pad_token_id=tok.eos_token_id,
        )
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    info["full_generate_seconds"] = time.time() - t0
    info["target_tokens"] = int(args.target_tokens)
    # For batched runs, "generated_tokens" counts tokens-per-sequence;
    # effective throughput multiplies by batch_size.
    new_tokens_per_seq = int(out.shape[1] - inputs.input_ids.shape[1])
    info["generated_tokens_per_seq"] = new_tokens_per_seq
    info["effective_tokens"] = new_tokens_per_seq * args.batch_size
    info["tokens_per_sec_total"] = info["effective_tokens"] / info["full_generate_seconds"]
    decode_time = max(info["full_generate_seconds"] - info["ttft_seconds"], 1e-6)
    info["tokens_per_sec_decode_only"] = (info["effective_tokens"] - args.batch_size) / decode_time

    print(f"[timing] full: {info['full_generate_seconds']:.1f}s "
          f"({info['effective_tokens']} effective tokens "
          f"= {new_tokens_per_seq}/seq × {args.batch_size})")
    print(f"[timing] avg tokens/sec (incl TTFT): {info['tokens_per_sec_total']:.1f}")
    print(f"[timing] decode-only tokens/sec:    {info['tokens_per_sec_decode_only']:.1f}")

    # GPU memory snapshot
    if torch.cuda.is_available():
        info["gpu_mem_alloc_mb"] = torch.cuda.memory_allocated(0) / 2**20
        info["gpu_mem_reserved_mb"] = torch.cuda.memory_reserved(0) / 2**20

    # Verdict
    pass_throughput = info["tokens_per_sec_total"] >= 20.0
    info["verdict"] = "PASS" if pass_throughput else "FAIL"
    info["pass_threshold_tokens_per_sec"] = 20.0

    # Estimate full-corpus generation cost at the measured rate.
    # batch=N processes N docs per generate() call.
    docs_full_corpus = 500  # 200 canary + 200 control + 100 distractor
    info["estimated_corpus_seconds"] = (
        docs_full_corpus / args.batch_size * info["full_generate_seconds"]
    )
    info["estimated_corpus_minutes"] = info["estimated_corpus_seconds"] / 60.0
    print(f"[timing] estimated 500-doc corpus at batch={args.batch_size}: "
          f"{info['estimated_corpus_minutes']:.0f} min "
          f"({info['estimated_corpus_minutes']/60:.1f} h)")

    # Write JSON next to the markdown
    out_md = args.out_md
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json = out_md.with_suffix(".json")
    out_json.write_text(json.dumps(info, indent=2))

    md = [
        "# P5 generation-throughput timing diagnostic",
        "",
        f"_Generated 2026-04-30 on Thunder instance 2._",
        "",
        "## Environment",
        "",
        f"- CUDA available: `{info['cuda_available']}` "
        f"(devices: {info['cuda_device_count']}, "
        f"name: `{info.get('cuda_device_name', '?')}`)",
        f"- torch: `{info['torch_version']}`",
        f"- model device (first param): `{info['model_device']}`",
        f"- model dtype: `{info['model_dtype']}`",
        f"- attention impl: `{info['attn_impl']}`",
        "",
        "## Timing",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Model load | {info['load_seconds']:.1f} s |",
        f"| Prompt tokens | {info['prompt_tokens']} |",
        f"| TTFT (1-token sampled) | {info['ttft_seconds']*1000:.1f} ms |",
        f"| Batch size | {info['batch_size']} |",
        f"| Full generate ({info['target_tokens']} tokens) | "
        f"{info['full_generate_seconds']:.1f} s |",
        f"| Generated tokens (per seq × batch) | "
        f"{info['generated_tokens_per_seq']} × {info['batch_size']} = "
        f"{info['effective_tokens']} |",
        f"| Avg tokens/sec (effective, incl TTFT) | "
        f"**{info['tokens_per_sec_total']:.1f}** |",
        f"| Decode-only tokens/sec | "
        f"{info['tokens_per_sec_decode_only']:.1f} |",
        f"| GPU memory allocated | "
        f"{info.get('gpu_mem_alloc_mb', 0):.0f} MiB |",
        "",
        "## Verdict",
        "",
        f"- **{info['verdict']}** at threshold ≥ "
        f"{info['pass_threshold_tokens_per_sec']:.0f} tokens/sec",
        f"- Estimated 500-doc corpus generation: "
        f"**{info['estimated_corpus_minutes']:.0f} min** "
        f"(~{info['estimated_corpus_minutes']/60:.1f} h) "
        f"at this throughput.",
        "",
        "## Reproduction",
        "",
        "    python scripts/p5_generation_timing.py",
        "",
        "Source: `scripts/p5_generation_timing.py`. "
        "Loads google/gemma-2-2b in bf16 on cuda:0; runs 1024-token "
        "generate with `do_sample=True`, `temperature=0.85`, `top_p=0.92`. "
        "No `min_new_tokens` (the previous v2 generator's likely culprit "
        "for the apparent hang).",
    ]
    out_md.write_text("\n".join(md) + "\n")
    print(f"[timing] wrote {out_md} and {out_json}")
    return 0 if pass_throughput else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
