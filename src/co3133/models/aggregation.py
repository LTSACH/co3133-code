"""Feature aggregation. Sequence methods skip padding when a mask is provided."""

from __future__ import annotations

import torch
from torch import nn


class IdentityAggregation(nn.Module):
    """Keep the tensor. Typical shape ``(B, D)``."""

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        return x


class FlattenAggregation(nn.Module):
    """Flatten after the batch axis. ``(B, C, H, W)`` becomes ``(B, C*H*W)``."""

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        return x.flatten(start_dim=1)


class GlobalAveragePooling(nn.Module):
    """Average spatial dimensions. ``(B, C, H, W)`` becomes ``(B, C)``."""

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"GlobalAveragePooling expects (B, C, H, W), received shape {tuple(x.shape)}.")
        return x.mean(dim=(-2, -1))


class MeanPooling(nn.Module):
    """Average a sequence. ``(B, L, D)`` becomes ``(B, D)``. Padding is excluded."""

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if mask is None:
            return x.mean(dim=1)
        weights = mask.to(dtype=x.dtype).unsqueeze(-1)
        return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1)


class MaxPooling(nn.Module):
    """Max-pool a sequence. ``(B, L, D)`` becomes ``(B, D)``. Padding is excluded."""

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if mask is None:
            return x.max(dim=1).values
        filled = x.masked_fill(mask.unsqueeze(-1) == 0, torch.finfo(x.dtype).min)
        return filled.max(dim=1).values


class LastValidState(nn.Module):
    """Take the last non-padding state. ``(B, L, D)`` becomes ``(B, D)``."""

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if lengths is None and mask is not None:
            lengths = mask.sum(dim=1)
        if lengths is None:
            return x[:, -1]
        index = (lengths.to(dtype=torch.long) - 1).clamp(min=0)
        batch = torch.arange(x.size(0), device=x.device)
        return x[batch, index]


class CLSTokenSelection(nn.Module):
    """Read the first position. The CLS vector must already sit at index 0."""

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        return x[:, 0]


class AttentionPooling(nn.Module):
    """Learned weighted average over a sequence. ``(B, L, D)`` becomes ``(B, D)``."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.score = nn.Linear(embed_dim, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        logits = self.score(x).squeeze(-1)
        if mask is not None:
            logits = logits.masked_fill(mask == 0, torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=-1).unsqueeze(1)
        return torch.bmm(weights, x).squeeze(1)
