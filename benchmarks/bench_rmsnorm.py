"""Benchmark: Triton fused RMSNorm vs. PyTorch eager.

Usage:  python benchmarks/bench_rmsnorm.py [--dtype float16|bfloat16|float32] [--tokens 8192]

Reports median latency (ms) for forward and forward+backward, and the peak
extra VRAM each implementation allocates during a fwd+bwd step.
"""

import argparse
import statistics

import torch

from hypershock.kernels.rmsnorm import rms_norm


def torch_rms_norm(x, weight, eps=1e-6):
    # Typical eager implementation (HF Llama style): every op is a separate
    # kernel launch that reads from and writes back to HBM.
    x32 = x.float()
    variance = x32.pow(2).mean(-1, keepdim=True)
    x32 = x32 * torch.rsqrt(variance + eps)
    return weight * x32.to(x.dtype)


def time_ms(fn, warmup=10, iters=50):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def peak_extra_mb(fn):
    """Peak memory allocated *above* what was already live when fn started."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20


def bench(impl, M, N, dtype):
    x = torch.randn(M, N, device="cuda", dtype=dtype, requires_grad=True)
    w = torch.ones(N, device="cuda", dtype=dtype, requires_grad=True)
    dy = torch.randn(M, N, device="cuda", dtype=dtype)

    def fwd():
        with torch.no_grad():
            impl(x, w)

    def fwd_bwd():
        x.grad = None
        w.grad = None
        impl(x, w).backward(dy)

    fwd_bwd()  # trigger Triton JIT compile before measuring anything
    return time_ms(fwd), time_ms(fwd_bwd), peak_extra_mb(fwd_bwd)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--tokens", type=int, default=8192, help="rows M = batch * seq_len")
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("This benchmark needs a CUDA GPU.")

    dtype = getattr(torch, args.dtype)
    M = args.tokens
    print(f"GPU: {torch.cuda.get_device_name()}  dtype: {args.dtype}  rows: {M}\n")
    hdr = (f"{'N':>6} | {'fwd torch':>9} {'fwd triton':>10} {'speedup':>7} | "
           f"{'f+b torch':>9} {'f+b triton':>10} {'speedup':>7} | "
           f"{'VRAM torch':>10} {'VRAM triton':>11} {'saved':>8}")
    print(hdr)
    print("-" * len(hdr))

    for N in (1024, 2048, 4096):
        tf, tfb, tmem = bench(torch_rms_norm, M, N, dtype)
        hf, hfb, hmem = bench(rms_norm, M, N, dtype)
        print(f"{N:>6} | {tf:>7.3f}ms {hf:>8.3f}ms {tf / hf:>6.2f}x | "
              f"{tfb:>7.3f}ms {hfb:>8.3f}ms {tfb / hfb:>6.2f}x | "
              f"{tmem:>8.1f}MB {hmem:>9.1f}MB {tmem - hmem:>6.1f}MB")


if __name__ == "__main__":
    main()
