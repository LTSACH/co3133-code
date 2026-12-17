"""Classification heads. Every head returns logits, not probabilities."""

from __future__ import annotations

import torch
from torch import nn


class LinearHead(nn.Module):
    """Linear map from features to logits.

    Binary tasks use ``out_features=1``. Multiclass and multilabel tasks use one logit per class.
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        return self.linear(x)
