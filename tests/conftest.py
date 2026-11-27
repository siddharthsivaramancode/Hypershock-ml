"""Without a CUDA GPU, run every Triton kernel through Triton's CPU interpreter.

This must happen before `triton.jit` decorates anything (i.e. before hypershock
is imported), which is why it lives in conftest.py.
"""

import os

import torch

if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")
