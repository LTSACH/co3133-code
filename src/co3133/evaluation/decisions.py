"""Decision rules. They turn logits into probabilities or labels and do not choose thresholds from the test set."""

from __future__ import annotations

import torch


def sigmoid_probabilities(logits: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(logits)


def softmax_probabilities(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits, dim=-1)


def binary_predictions(logits: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Threshold one logit per example. Returns a boolean tensor shaped like ``logits``."""

    return sigmoid_probabilities(logits) >= threshold


def multiclass_predictions(logits: torch.Tensor) -> torch.Tensor:
    """Predicted class index from ``(N, K)`` logits."""

    return logits.argmax(dim=-1)


def multilabel_predictions(logits: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Independent threshold on each logit. Returns a boolean tensor shaped like ``logits``."""

    return sigmoid_probabilities(logits) >= threshold
