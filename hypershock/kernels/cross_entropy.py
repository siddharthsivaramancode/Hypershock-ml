"""Fused cross-entropy in Triton (forward + backward in one pass over the logits).

Why: for Qwen's 151,936-token vocab, eager `F.cross_entropy` upcasts logits to
fp32 and materializes softmax probabilities of the same size for backward.
At 2,048 tokens that is 2048 * 151936 * 4 B = 1.24 GB per copy.

What this kernel does, per row (one token), entirely on-chip:
  pass 1: stream the row in BLOCK-sized chunks, maintaining an *online*
          log-sum-exp in fp32:  m = running max,  s = sum(exp(x - m)),
          rescaling s by exp(m_old - m_new) whenever the max grows.
          loss = (m + log s) - x[target]
  pass 2: (only if a gradient is needed) stream the row again and overwrite
          the logits *in place* with dloss/dlogits = softmax(x) - onehot(target).

No fp32 (M, V) tensor is ever allocated: the gradient lives in the logits'
own storage (fp16/bf16/fp32). Backward is then a single in-place row scale
by the upstream gradient.

CAVEAT (same contract as Liger/Unsloth fused CE): when gradients are needed
the input logits tensor is overwritten. That is safe when the logits come
from a Linear layer (its backward needs the layer *input*, not its output),
which is the LM-head case. Don't reuse `logits` after calling this.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from hypershock.kernels.utils import use_triton


@triton.jit
def _cross_entropy_kernel(
    X,                  # (M, V) logits; overwritten with gradients if COMPUTE_GRAD
    stride_x,
    TARGETS,            # (M,) int64
    LOSS,               # (M,) fp32 per-row loss
    V,
    ignore_index,
    BLOCK_SIZE: tl.constexpr,
    COMPUTE_GRAD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    X += row * stride_x

    target = tl.load(TARGETS + row)
    valid = target != ignore_index
    safe_target = tl.where(valid, target, 0)
    x_target = tl.load(X + safe_target).to(tl.float32)

    # ---- pass 1: online log-sum-exp ----
    m = float("-inf")
    s = 0.0
    for start in range(0, V, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        x = tl.load(X + cols, mask=cols < V, other=float("-inf")).to(tl.float32)
        m_new = tl.maximum(m, tl.max(x, axis=0))
        s = s * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new
    lse = m + tl.log(s)

    tl.store(LOSS + row, tl.where(valid, lse - x_target, 0.0))

    # ---- pass 2: in-place gradient  softmax - onehot ----
    if COMPUTE_GRAD:
        for start in range(0, V, BLOCK_SIZE):
            cols = start + tl.arange(0, BLOCK_SIZE)
            mask = cols < V
            x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
            g = tl.exp(x - lse)
            g = tl.where(cols == safe_target, g - 1.0, g)
            g = tl.where(valid, g, 0.0)
            tl.store(X + cols, g.to(X.dtype.element_ty), mask=mask)


def _launch_config(V: int):
    block_size = min(32768, triton.next_power_of_2(V))
    if block_size >= 32768:
        num_warps = 32
    elif block_size >= 8192:
        num_warps = 16
    elif block_size >= 2048:
        num_warps = 8
    else:
        num_warps = 4
    return block_size, num_warps


class FusedCrossEntropyFunction(torch.autograd.Function):
    """Returns per-row losses (M,) in fp32. Reductions are done outside in torch."""

    @staticmethod
    def forward(ctx, logits: torch.Tensor, targets: torch.Tensor, ignore_index: int):
        assert logits.dim() == 2, "expected (M, V) logits"
        if logits.stride(-1) != 1:
            logits = logits.contiguous()
        targets = targets.contiguous().to(torch.int64)
        M, V = logits.shape
        losses = torch.empty(M, dtype=torch.float32, device=logits.device)
        compute_grad = ctx.needs_input_grad[0]
        block_size, num_warps = _launch_config(V)

        _cross_entropy_kernel[(M,)](
            logits, logits.stride(0), targets, losses, V, ignore_index,
            BLOCK_SIZE=block_size, COMPUTE_GRAD=compute_grad, num_warps=num_warps,
        )
        if compute_grad:
            # `logits` now holds softmax - onehot (zeros on ignored rows).
            ctx.save_for_backward(logits)
        return losses

    @staticmethod
    def backward(ctx, grad_losses: torch.Tensor):
        (grad,) = ctx.saved_tensors
        # dL/dlogits[i] = grad_losses[i] * (softmax_i - onehot_i); scale rows in place.
        grad.mul_(grad_losses.unsqueeze(1).to(grad.dtype))
        return grad, None, None


def _torch_cross_entropy_rows(logits, targets, ignore_index):
    return F.cross_entropy(logits.float(), targets, ignore_index=ignore_index, reduction="none")


def fused_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
    reduction: str = "mean",
) -> torch.Tensor:
    """Drop-in for ``F.cross_entropy(logits, targets, ignore_index=...)`` on (M, V) logits.

    Loss math is always fp32. See module docstring for the in-place caveat.
    """
    if use_triton(logits):
        losses = FusedCrossEntropyFunction.apply(logits, targets, ignore_index)
    else:
        losses = _torch_cross_entropy_rows(logits, targets, ignore_index)

    if reduction == "none":
        return losses
    if reduction == "sum":
        return losses.sum()
    if reduction == "mean":
        n_valid = (targets != ignore_index).sum()
        return losses.sum() / n_valid
    raise ValueError(f"unknown reduction {reduction!r}")
