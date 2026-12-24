"""Autocast precision shared by training, eval and generation."""
from __future__ import annotations

import torch

AMP_DTYPES = ("auto", "bf16", "fp16", "fp32")


def autocast_dtype(name: str, device: torch.device) -> torch.dtype | None:
    """amp_dtype name -> autocast dtype, or None = fp32 without autocast (always on CPU).

    auto: bf16 where the GPU runs it natively (Ampere and newer), else fp16 (Turing, e.g. Kaggle's T4, which
    only emulates bf16); fp16 training needs a GradScaler."""
    assert name in AMP_DTYPES, f"amp_dtype must be one of {AMP_DTYPES}, got {name!r}"
    if device.type != "cuda" or name == "fp32":
        return None
    if name == "auto":
        return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    return torch.bfloat16 if name == "bf16" else torch.float16
