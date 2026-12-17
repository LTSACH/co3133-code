"""Feature encoders. They change representation and keep a batch dimension."""

from __future__ import annotations

import torch
from torch import nn


class LinearEncoder(nn.Module):
    """Affine map plus ReLU. ``(B, D_in)`` to ``(B, D_out)``."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        return self.activation(self.linear(x))


class MLPEncoder(nn.Module):
    """Two linear layers with ReLU. ``(B, D_in)`` to ``(B, D_out)``."""

    def __init__(self, in_features: int, hidden_dim: int, out_features: int | None = None) -> None:
        super().__init__()
        out_features = hidden_dim if out_features is None else out_features
        self.out_features = out_features
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_features),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        return self.net(x)


class CNNEncoder(nn.Module):
    """Two convolution blocks for small images such as MNIST.

    Input ``(B, C, H, W)``. Output ``(B, out_channels, H/4, W/4)`` when ``H`` and ``W``
    are divisible by 4, which is true for MNIST.
    """

    def __init__(self, in_channels: int = 1, out_channels: int = 128) -> None:
        super().__init__()
        self.out_channels = out_channels
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        return self.net(x)


class _RecurrentEncoder(nn.Module):
    """Batch-first recurrent encoder. Output keeps the sequence: ``(B, L, H)``."""

    def __init__(self, kind: str, input_size: int, hidden_size: int, num_layers: int = 1) -> None:
        super().__init__()
        rnn_cls = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[kind]
        self.rnn = rnn_cls(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.hidden_size = hidden_size

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if lengths is None and mask is not None:
            lengths = mask.sum(dim=1)
        if lengths is not None:
            lengths = lengths.to(dtype=torch.long).clamp(min=1).cpu()
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
            output, _hidden = self.rnn(packed)
            output, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True, total_length=x.size(1))
            return output
        output, _hidden = self.rnn(x)
        return output


class RNNEncoder(_RecurrentEncoder):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1) -> None:
        super().__init__("rnn", input_size, hidden_size, num_layers)


class LSTMEncoder(_RecurrentEncoder):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1) -> None:
        super().__init__("lstm", input_size, hidden_size, num_layers)


class GRUEncoder(_RecurrentEncoder):
    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1) -> None:
        super().__init__("gru", input_size, hidden_size, num_layers)


class TransformerEncoder(nn.Module):
    """Transformer encoder over a sequence ``(B, L, D)``.

    A learned positional vector is added before the encoder layers.
    ``mask`` marks valid positions with 1 and padding with 0.
    Set ``prepend_cls=True`` to insert a CLS vector before the encoder layers.
    The mask grows by one valid position when a CLS token is inserted.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 4,
        num_layers: int = 2,
        ff_dim: int | None = None,
        dropout: float = 0.1,
        max_len: int = 512,
        prepend_cls: bool = False,
    ) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim {embed_dim} must be divisible by num_heads {num_heads}.")
        self.embed_dim = embed_dim
        self.prepend_cls = prepend_cls
        self.position = nn.Parameter(torch.zeros(1, max_len, embed_dim))
        nn.init.normal_(self.position, std=0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, embed_dim)) if prepend_cls else None
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim or embed_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"TransformerEncoder expects (B, L, D), received shape {tuple(x.shape)}.")
        if self.cls is not None:
            cls = self.cls.expand(x.size(0), -1, -1)
            x = torch.cat([cls, x], dim=1)
            if mask is not None:
                ones = torch.ones(mask.size(0), 1, device=mask.device, dtype=mask.dtype)
                mask = torch.cat([ones, mask], dim=1)
        length = x.size(1)
        if length > self.position.size(1):
            raise ValueError(f"Sequence length {length} exceeds max_len {self.position.size(1)}.")
        x = x + self.position[:, :length]
        key_padding = None
        if mask is not None:
            key_padding = mask[:, :length] == 0
        return self.encoder(x, src_key_padding_mask=key_padding)


class MambaEncoder(nn.Module):
    """Optional sequence encoder backed by the ``mamba-ssm`` package.

    The core tutorials do not import this class. Constructing it raises a clear
    error when ``mamba-ssm`` is not installed.
    """

    def __init__(self, embed_dim: int, d_state: int = 16, d_conv: int = 4, expand: int = 2) -> None:
        super().__init__()
        try:
            from mamba_ssm import Mamba
        except ImportError as exc:
            raise ImportError(
                "MambaEncoder requires the optional package mamba-ssm. "
                "The classification tutorials run without it. Install mamba-ssm only in a supported CUDA environment."
            ) from exc
        self.layer = Mamba(d_model=embed_dim, d_state=d_state, d_conv=d_conv, expand=expand)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None, lengths: torch.Tensor | None = None) -> torch.Tensor:
        return self.layer(x)
