"""Call a component with optional mask and lengths when it accepts them."""

from __future__ import annotations

import inspect
from typing import Any

import torch
from torch import nn


def call_component(module: nn.Module, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
    """Apply ``module`` to ``x``.

    Standard PyTorch modules such as ``nn.Linear`` only receive ``x``.
    Components that declare ``mask`` or ``lengths`` receive those tensors.
    """

    try:
        parameters = inspect.signature(module.forward).parameters
    except (TypeError, ValueError):
        return module(x)
    kwargs: dict[str, Any] = {}
    if mask is not None and "mask" in parameters:
        kwargs["mask"] = mask
    if lengths is not None and "lengths" in parameters:
        kwargs["lengths"] = lengths
    return module(x, **kwargs)


class Classifier(nn.Module):
    """Composable classifier: adapter, encoder, aggregation, then head.

    The module returns logits. Losses and decision rules stay outside the model.
    ``mask`` uses 1 for real tokens and 0 for padding. ``lengths`` counts real tokens.
    """

    def __init__(self, adapter: nn.Module, encoder: nn.Module, aggregation: nn.Module, head: nn.Module) -> None:
        super().__init__()
        self.adapter = adapter
        self.encoder = encoder
        self.aggregation = aggregation
        self.head = head

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if lengths is None and mask is not None:
            lengths = mask.sum(dim=1)
        x = call_component(self.adapter, x, mask, lengths)
        x = call_component(self.encoder, x, mask, lengths)
        x = call_component(self.aggregation, x, mask, lengths)
        logits = call_component(self.head, x, mask, lengths)
        return logits
