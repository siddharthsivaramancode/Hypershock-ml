import os

import torch


def triton_interpret_enabled() -> bool:
    return os.environ.get("TRITON_INTERPRET") == "1"


def use_triton(t: torch.Tensor) -> bool:
    """Triton kernels run on CUDA tensors, or on CPU under TRITON_INTERPRET=1."""
    return t.is_cuda or triton_interpret_enabled()
