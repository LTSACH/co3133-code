"""Input adapters. Each module changes the tensor layout and returns features, not logits."""

from __future__ import annotations

import torch
from torch import nn


class IdentityAdapter(nn.Module):
    """Return the input unchanged. Input and output shape: ``(B, D)`` or any rank."""

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        return x


class LinearProjection(nn.Module):
    """Project the last dimension: ``(..., D_in)`` to ``(..., D_out)``."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.proj = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        return self.proj(x)


class FlattenAdapter(nn.Module):
    """Flatten every dimension after the batch: ``(B, C, H, W)`` to ``(B, C*H*W)``."""

    def __init__(self, start_dim: int = 1) -> None:
        super().__init__()
        self.flatten = nn.Flatten(start_dim=start_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        return self.flatten(x)


class PatchEmbedding(nn.Module):
    """Split an image into non-overlapping patches and project each patch.

    Input ``(B, C, H, W)``. Output ``(B, L, D)`` with ``L = (H/P) * (W/P)``.
    ``H`` and ``W`` must both equal ``image_size`` and be divisible by ``patch_size``.
    """

    def __init__(self, image_size: int = 28, patch_size: int = 7, in_channels: int = 1, embed_dim: int = 128) -> None:
        super().__init__()
        if image_size % patch_size != 0:
            raise ValueError(f"image_size {image_size} is not divisible by patch_size {patch_size}.")
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid = image_size // patch_size
        self.num_patches = self.grid * self.grid
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"PatchEmbedding expects (B, C, H, W), received shape {tuple(x.shape)}.")
        _, _, height, width = x.shape
        if height != self.image_size or width != self.image_size:
            raise ValueError(
                f"PatchEmbedding expects images of size {self.image_size}x{self.image_size}, received {height}x{width}."
            )
        if height % self.patch_size != 0 or width % self.patch_size != 0:
            raise ValueError(f"Image size {(height, width)} is not divisible by patch_size {self.patch_size}.")
        patches = self.proj(x)
        return patches.flatten(2).transpose(1, 2)


class TokenEmbedding(nn.Module):
    """Map token ids ``(B, L)`` to vectors ``(B, L, D)``."""

    def __init__(self, vocab_size: int, embed_dim: int, padding_idx: int = 0) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        self.padding_idx = padding_idx

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if x.dtype != torch.long:
            x = x.long()
        return self.embedding(x)


class TimeSeriesProjection(nn.Module):
    """Project each time step: ``(B, T, F)`` to ``(B, T, D)``."""

    def __init__(self, in_features: int, embed_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(in_features, embed_dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"TimeSeriesProjection expects (B, T, F), received shape {tuple(x.shape)}.")
        return self.proj(x)


class BagOfWords(nn.Module):
    """Turn token ids ``(B, L)`` into normalized counts ``(B, vocab_size)``.

    Padding positions are ignored. The pad-index column is set to zero.
    """

    def __init__(self, vocab_size: int, padding_idx: int = 0) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.padding_idx = padding_idx

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if x.dtype != torch.long:
            x = x.long()
        counts = torch.zeros(x.size(0), self.vocab_size, device=x.device, dtype=torch.float)
        weights = torch.ones_like(x, dtype=torch.float)
        if mask is not None:
            weights = weights * mask.to(dtype=torch.float)
        weights = weights.masked_fill(x == self.padding_idx, 0)
        index = x.clamp(min=0, max=self.vocab_size - 1)
        counts.scatter_add_(1, index, weights)
        counts[:, self.padding_idx] = 0
        totals = counts.sum(dim=1, keepdim=True).clamp(min=1)
        return counts / totals
