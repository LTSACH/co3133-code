"""Parameter counts and inference timing."""

from __future__ import annotations

import time

import torch
from torch import nn


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def benchmark_inference_ms(
    model: nn.Module,
    batch: torch.Tensor,
    device: torch.device,
    warmup: int = 5,
    repeats: int = 20,
    mask: torch.Tensor | None = None,
    lengths: torch.Tensor | None = None,
) -> float:
    """Mean milliseconds for one forward pass. The GPU is synchronized when it is used."""

    from co3133.models.classifier import call_component

    model.eval()
    batch = batch.to(device)
    if mask is not None:
        mask = mask.to(device)
    if lengths is not None:
        lengths = lengths.to(device)

    def step() -> None:
        call_component(model, batch, mask, lengths)

    with torch.inference_mode():
        for _ in range(warmup):
            step()
            if device.type == "cuda":
                torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(repeats):
            step()
            if device.type == "cuda":
                torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    return (elapsed / repeats) * 1000
