"""Fused RMSNorm in Triton.

    y = x / sqrt(mean(x^2) + eps) * w

Layout: the input is viewed as a 2D matrix of M rows x N columns (N = hidden size).
Each row is normalized independently, so the row is the natural unit of parallelism.

Precision recipe (same as Llama / HF): load in fp16/bf16, do all math in fp32,
cast back to the input dtype only when storing. fp32 is used for the sum of
squares because summing 4096 squared fp16 values overflows/loses precision fast.
"""

import torch
import triton
import triton.language as tl

from hypershock.kernels.utils import use_triton


# --------------------------------------------------------------------------- #
# Forward kernel: one program instance (= one CTA / thread block) per row.
# --------------------------------------------------------------------------- #
@triton.jit
def _rmsnorm_fwd_kernel(
    X, W, Y, RSTD,          # pointers
    stride_x, stride_y,     # elements to jump to get from row i to row i+1
    N,                      # hidden size (number of valid columns)
    eps,
    BLOCK_SIZE: tl.constexpr,  # next power of 2 >= N, fixed at compile time
):
    # Which row am I? Cast to int64 so row * stride can't overflow int32 on big tensors.
    row = tl.program_id(0).to(tl.int64)

    # A vector of column indices [0, 1, ..., BLOCK_SIZE-1]. Every lane of the
    # block handles a slice of these; the mask turns off the padded tail.
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    # Pointer arithmetic: base pointer + row offset + column offsets = a vector
    # of addresses. One tl.load pulls the whole row from HBM into registers/SRAM.
    x = tl.load(X + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)

    # Reduction across the row, entirely on-chip. Masked lanes loaded 0.0,
    # so they contribute nothing to the sum; divide by the true N.
    var = tl.sum(x * x, axis=0) / N
    rstd = 1.0 / tl.sqrt(var + eps)

    # Save 1/rms (one fp32 per row) for the backward pass: far cheaper than
    # saving any normalized intermediate of size N.
    tl.store(RSTD + row, rstd)

    y = x * rstd * w
    tl.store(Y + row * stride_y + cols, y.to(Y.dtype.element_ty), mask=mask)


# --------------------------------------------------------------------------- #
# Backward kernel.
#
# With x_hat = x * rstd and g = dy * w:
#   dx = rstd * (g - x_hat * mean(g * x_hat))
#   dw = sum over rows of (dy * x_hat)
#
# dx is per-row, but dw is a reduction over ALL rows. Instead of one program
# per row (which would need an (M, N) buffer for dw partials), we launch a
# fixed number of programs (~#SMs). Each walks a contiguous chunk of rows and
# accumulates its dw partial in fp32 registers, writing one (N,) row at the
# end. The host then sums the small (num_programs, N) buffer.
# --------------------------------------------------------------------------- #
@triton.jit
def _rmsnorm_bwd_kernel(
    DY, X, W, RSTD, DX, DW_PARTIAL,
    stride_dy, stride_x, stride_dx,
    M, N,
    rows_per_program,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N

    row_start = pid.to(tl.int64) * rows_per_program
    row_end = tl.minimum(row_start + rows_per_program, M)

    # Advance base pointers to this program's first row (64-bit pointer math).
    DY += row_start * stride_dy
    X += row_start * stride_x
    DX += row_start * stride_dx
    RSTD += row_start

    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    dw_acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)

    for _ in range(row_start, row_end):
        x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DY + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD)

        x_hat = x * rstd
        g = dy * w
        c = tl.sum(g * x_hat, axis=0) / N
        dx = rstd * (g - x_hat * c)
        tl.store(DX + cols, dx.to(DX.dtype.element_ty), mask=mask)

        dw_acc += dy * x_hat

        DY += stride_dy
        X += stride_x
        DX += stride_dx
        RSTD += 1

    tl.store(DW_PARTIAL + pid * N + cols, dw_acc, mask=mask)


# --------------------------------------------------------------------------- #
# Host side
# --------------------------------------------------------------------------- #
def _launch_config(N: int, element_size: int):
    # A whole row must fit in one block. 64 KB per row is a sane upper bound
    # (it caps register pressure; see the Triton layernorm tutorial).
    max_fused = 65536 // element_size
    block_size = triton.next_power_of_2(N)
    if block_size > max_fused:
        raise ValueError(f"RMSNorm hidden size {N} too large for a single-block row (max {max_fused}).")
    # More warps for wider rows, so each thread holds a manageable number of elements.
    if block_size >= 32768:
        num_warps = 32
    elif block_size >= 8192:
        num_warps = 16
    elif block_size >= 2048:
        num_warps = 8
    else:
        num_warps = 4
    return block_size, num_warps


def _num_sms(device: torch.device) -> int:
    if device.type == "cuda":
        return torch.cuda.get_device_properties(device).multi_processor_count
    return 4  # CPU / TRITON_INTERPRET=1 path: value only affects work splitting


def _as_rows(t: torch.Tensor, N: int) -> torch.Tensor:
    t = t.reshape(-1, N)
    # The kernels assume unit stride along the hidden dim.
    return t if t.stride(-1) == 1 else t.contiguous()


class RMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float):
        shape = x.shape
        N = shape[-1]
        x2 = _as_rows(x, N)
        weight = weight.contiguous()
        M = x2.shape[0]

        y = torch.empty_like(x2)
        rstd = torch.empty(M, dtype=torch.float32, device=x.device)
        block_size, num_warps = _launch_config(N, x.element_size())

        _rmsnorm_fwd_kernel[(M,)](
            x2, weight, y, rstd,
            x2.stride(0), y.stride(0),
            N, eps,
            BLOCK_SIZE=block_size, num_warps=num_warps,
        )

        ctx.save_for_backward(x2, weight, rstd)
        ctx.block_size = block_size
        ctx.num_warps = num_warps
        return y.view(shape)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x2, weight, rstd = ctx.saved_tensors
        M, N = x2.shape
        shape = dy.shape
        dy2 = _as_rows(dy, N)

        dx = torch.empty_like(x2)
        num_programs = min(M, _num_sms(x2.device))
        rows_per_program = triton.cdiv(M, num_programs)
        dw_partial = torch.empty((num_programs, N), dtype=torch.float32, device=x2.device)

        _rmsnorm_bwd_kernel[(num_programs,)](
            dy2, x2, weight, rstd, dx, dw_partial,
            dy2.stride(0), x2.stride(0), dx.stride(0),
            M, N,
            rows_per_program,
            BLOCK_SIZE=ctx.block_size, num_warps=ctx.num_warps,
        )

        dw = dw_partial.sum(dim=0).to(weight.dtype)
        return dx.view(shape), dw, None


def _torch_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x32 = x.float()
    rstd = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x32 * rstd * weight.float()).to(x.dtype)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Fused RMSNorm over the last dimension of ``x``.

    Uses the Triton kernel on CUDA (or on CPU under TRITON_INTERPRET=1); otherwise
    falls back to the numerically identical PyTorch recipe so CPU code paths work.
    """
    if use_triton(x):
        return RMSNormFunction.apply(x, weight, eps)
    return _torch_rms_norm(x, weight, eps)
