"""Numerical parity: Triton RMSNorm vs. a pure-PyTorch reference.

Runs on CUDA when available. Without a GPU, set TRITON_INTERPRET=1 to run the
same Triton kernels on CPU through Triton's interpreter (slow, but exercises
the exact pointer math and masking).
"""

import os

import pytest
import torch

from hypershock.kernels.rmsnorm import rms_norm

INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = "cuda" if torch.cuda.is_available() else ("cpu" if INTERPRET else None)

if DEVICE is None:
    pytest.skip("needs a CUDA GPU or TRITON_INTERPRET=1", allow_module_level=True)


def _dtypes():
    dts = [torch.float32, torch.float16]
    # T4 (sm_75) has no native bf16; only test it on Ampere+ (or in the interpreter).
    if INTERPRET or (DEVICE == "cuda" and torch.cuda.get_device_capability()[0] >= 8):
        dts.append(torch.bfloat16)
    return dts


# Tolerances reflect the storage dtype of the outputs (math is fp32 in both paths).
TOL = {
    torch.float32: dict(atol=1e-5, rtol=1e-5),
    torch.float16: dict(atol=1e-2, rtol=1e-2),
    torch.bfloat16: dict(atol=5e-2, rtol=5e-2),
}


def reference_rms_norm(x, weight, eps):
    """Same precision recipe as the kernel: upcast, compute in fp32, downcast."""
    x32 = x.float()
    rstd = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x32 * rstd * weight.float()).to(x.dtype)


# 1000 is a non-power-of-2 size, which exercises the column mask (BLOCK_SIZE=1024).
@pytest.mark.parametrize("hidden", [1024, 2048, 4096, 1000])
@pytest.mark.parametrize("dtype", _dtypes(), ids=str)
def test_rmsnorm_forward_backward(hidden, dtype):
    torch.manual_seed(0)
    eps = 1e-6
    batch, seq = (2, 16) if INTERPRET else (4, 128)

    x = torch.randn(batch, seq, hidden, device=DEVICE, dtype=dtype)
    w = (1.0 + 0.1 * torch.randn(hidden, device=DEVICE)).to(dtype)
    dy = torch.randn_like(x)

    x_tri = x.clone().requires_grad_(True)
    w_tri = w.clone().requires_grad_(True)
    x_ref = x.clone().requires_grad_(True)
    w_ref = w.clone().requires_grad_(True)

    y_tri = rms_norm(x_tri, w_tri, eps)
    y_ref = reference_rms_norm(x_ref, w_ref, eps)

    assert y_tri.dtype == dtype and y_tri.shape == x.shape
    torch.testing.assert_close(y_tri, y_ref, **TOL[dtype])

    y_tri.backward(dy)
    y_ref.backward(dy)

    torch.testing.assert_close(x_tri.grad, x_ref.grad, **TOL[dtype])
    # dw sums over all rows, so its magnitude grows with M; compare relative to scale.
    dw_tol = dict(TOL[dtype])
    dw_tol["atol"] = dw_tol["atol"] * w_ref.grad.abs().max().item()
    torch.testing.assert_close(w_tri.grad, w_ref.grad, **dw_tol)
