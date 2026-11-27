"""Parity: fused Triton cross-entropy vs torch.nn.functional.cross_entropy."""

import os

import pytest
import torch
import torch.nn.functional as F

from hypershock.kernels.cross_entropy import fused_cross_entropy

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = "cuda" if torch.cuda.is_available() else ("cpu" if INTERPRET else None)
if DEVICE is None:
    pytest.skip("needs a CUDA GPU or TRITON_INTERPRET=1", allow_module_level=True)

TOL = {
    torch.float32: dict(atol=1e-5, rtol=1e-5),
    torch.float16: dict(atol=1e-2, rtol=1e-2),
}


def _make(M, V, dtype, ignore_some):
    torch.manual_seed(0)
    logits = (3.0 * torch.randn(M, V, device=DEVICE)).to(dtype)
    targets = torch.randint(0, V, (M,), device=DEVICE)
    if ignore_some:
        targets[::5] = -100
    return logits, targets


# 151936 = Qwen2.5 vocab (5 chunks of 32768 -> exercises the online LSE rescaling);
# 1000 is non-power-of-2 (exercises the tail mask).
@pytest.mark.parametrize("V", [1000, 32000, 151936])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids=str)
@pytest.mark.parametrize("ignore_some", [False, True], ids=["all_valid", "with_ignore"])
def test_cross_entropy_forward_backward(V, dtype, ignore_some):
    M = 8 if V > 100000 else 32
    logits, targets = _make(M, V, dtype, ignore_some)

    # Reference first: our kernel overwrites its input with gradients.
    ref_in = logits.clone().float().requires_grad_(True)
    ref_loss = F.cross_entropy(ref_in, targets, ignore_index=-100)
    ref_loss.backward()

    x = logits.clone().requires_grad_(True)
    loss = fused_cross_entropy(x, targets, ignore_index=-100)
    loss.backward()

    torch.testing.assert_close(loss, ref_loss, **TOL[dtype])
    assert x.grad.dtype == dtype
    torch.testing.assert_close(x.grad.float(), ref_in.grad, **TOL[dtype])


def test_reduction_none_and_weighted_backward():
    """Per-row losses with a non-uniform upstream grad (the GRPO use case)."""
    logits, targets = _make(16, 4096, torch.float32, ignore_some=True)
    w = torch.rand(16, device=DEVICE)

    ref_in = logits.clone().requires_grad_(True)
    ref = F.cross_entropy(ref_in, targets, ignore_index=-100, reduction="none")
    (ref * w).sum().backward()

    x = logits.clone().requires_grad_(True)
    out = fused_cross_entropy(x, targets, reduction="none")
    (out * w).sum().backward()

    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(x.grad, ref_in.grad, atol=1e-5, rtol=1e-5)


def test_no_grad_leaves_logits_untouched():
    logits, targets = _make(4, 1000, torch.float32, ignore_some=False)
    before = logits.clone()
    with torch.no_grad():
        fused_cross_entropy(logits, targets)
    assert torch.equal(logits, before)
