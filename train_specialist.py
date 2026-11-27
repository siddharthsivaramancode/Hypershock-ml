"""Hypershock CLI: offline GRPO self-specialization + Claude knowledge-pack export.

Examples:
  # Full run on a 16 GB T4 (download the model once, then it runs fully offline):
  python train_specialist.py --steps 60 --group-size 4

  # Fully offline after the first download:
  HF_HUB_OFFLINE=1 python train_specialist.py --local-files-only

  # 30-second CPU smoke run of the whole pipeline on a tiny random Qwen2:
  python train_specialist.py --tiny --steps 2 --max-new-tokens 16
"""

import argparse
import os
import sys
import time


def parse_args():
    p = argparse.ArgumentParser(description="Hypershock offline specialist trainer")
    p.add_argument("--steps", type=int, default=30, help="GRPO steps (one curriculum task per step)")
    p.add_argument("--group-size", type=int, default=4, help="G completions sampled per task")
    p.add_argument("--model-name", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--beta", type=float, default=0.04, help="KL penalty coefficient")
    p.add_argument("--grad-accum", type=int, default=4, help="tasks per optimizer update")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--local-files-only", action="store_true", help="never touch the network for weights")
    p.add_argument("--tiny", action="store_true", help="tiny random Qwen2 + byte tokenizer (pipeline smoke run)")
    return p.parse_args()


def banner(text: str):
    line = "=" * max(60, len(text) + 4)
    print(f"\n{line}\n  {text}\n{line}", flush=True)


def main():
    args = parse_args()

    import torch

    from hypershock.export import export_claude_specialist_pack
    from hypershock.lab import OfflineLabSandbox
    from hypershock.model import load_specialist_model, load_tiny_specialist_model
    from hypershock.trainer import GRPOConfig, HypershockGRPOTrainer

    banner("HYPERSHOCK - offline self-specialization engine")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name}  ({props.total_memory / 2**30:.1f} GB, sm_{props.major}{props.minor})")
    else:
        # Without CUDA, rms_norm / fused_cross_entropy dispatch to their numerically
        # identical PyTorch recipes (the Triton interpreter is ~6 ms per row: too slow
        # for a model; it is only used by the kernel tests).
        print("GPU: none - Triton kernels fall back to PyTorch on CPU (use --tiny for a smoke run)")

    t0 = time.perf_counter()
    if args.tiny:
        print("Model: tiny random Qwen2 (2 layers, hidden 64) + byte tokenizer")
        model, tokenizer = load_tiny_specialist_model(device=device)
    else:
        dtype = torch.float16 if device == "cuda" else torch.float32
        print(f"Model: {args.model_name} ({str(dtype).replace('torch.', '')})")
        model, tokenizer = load_specialist_model(
            args.model_name, device=device, dtype=dtype, local_files_only=args.local_files_only
        )
    n_patched = sum(1 for m in model.modules() if getattr(m, "_hypershock_triton", False))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Triton RMSNorm modules patched: {n_patched}")
    print(f"LoRA trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")
    print(f"Loaded in {time.perf_counter() - t0:.1f}s")

    cfg = GRPOConfig(
        steps=args.steps,
        group_size=args.group_size,
        max_new_tokens=args.max_new_tokens,
        learning_rate=args.lr,
        beta=args.beta,
        grad_accum_steps=args.grad_accum,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    trainer = HypershockGRPOTrainer(model, tokenizer, sandbox=OfflineLabSandbox(), config=cfg)

    banner(f"GRPO self-training: {cfg.steps} steps x G={cfg.group_size}")
    metrics = trainer.train()

    banner("Exporting Claude specialist pack")
    pack = export_claude_specialist_pack(
        trainer.metrics_path, trainer.trajectories_path, os.path.join(args.output_dir, "SPECIALIST_CLAUDE.md")
    )
    s = metrics["summary"]
    print(f"Held-out pass rate : {s['baseline_pass_rate']:.0%} -> {s['final_pass_rate']:.0%}")
    print(f"Held-out reward    : {s['baseline_mean_reward']:.3f} -> {s['final_mean_reward']:.3f}")
    if s.get("peak_vram_mb"):
        print(f"Peak VRAM          : {s['peak_vram_mb']:.0f} MB")
    print(f"Adapter            : {trainer.adapter_dir}")
    print(f"Metrics            : {trainer.metrics_path}")
    print(f"Knowledge pack     : {pack}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
