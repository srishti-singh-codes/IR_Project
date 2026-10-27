"""Device / dtype selection that works on CUDA, Apple Silicon (MPS) and CPU."""
from __future__ import annotations

import os

import torch


def get_device(prefer: str | None = None) -> torch.device:
    prefer = prefer or os.environ.get("ER_DEVICE")
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_dtype(device: torch.device, want: str = "auto") -> torch.dtype:
    """bf16 on CUDA (Ampere+) and MPS (macOS 14+), fp16 on older CUDA, fp32 on CPU."""
    if want != "auto":
        return {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[want]
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if device.type == "mps":
        return torch.bfloat16
    return torch.float32


def empty_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def describe() -> str:
    d = get_device()
    parts = [f"torch={torch.__version__}", f"device={d}", f"dtype={get_dtype(d)}"]
    if d.type == "cuda":
        parts.append(torch.cuda.get_device_name(0))
    return " ".join(parts)
