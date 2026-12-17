"""Classification metrics computed from logits or hard predictions."""

from __future__ import annotations

import torch

from co3133.evaluation.decisions import binary_predictions, multiclass_predictions, multilabel_predictions


def accuracy_from_predictions(predictions: torch.Tensor, targets: torch.Tensor) -> float:
    predictions = predictions.reshape(targets.shape)
    return (predictions == targets).float().mean().item()


def confusion_matrix(predictions: torch.Tensor, targets: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Rows are true classes and columns are predicted classes."""

    predictions = predictions.view(-1).to(dtype=torch.long)
    targets = targets.view(-1).to(dtype=torch.long)
    table = torch.zeros(num_classes, num_classes, dtype=torch.long)
    index = targets * num_classes + predictions
    counts = torch.bincount(index, minlength=num_classes * num_classes)
    return counts.reshape(num_classes, num_classes)


def _safe_divide(numerator: torch.Tensor, denominator: torch.Tensor) -> torch.Tensor:
    return torch.where(denominator > 0, numerator / denominator, torch.zeros_like(numerator, dtype=torch.float))


def scores_from_confusion(matrix: torch.Tensor, average: str = "macro") -> dict[str, float]:
    """Precision, recall, and F1 from a confusion matrix.

    ``average`` is ``macro``, ``micro``, or ``weighted``.
    """

    true_positive = matrix.diag().to(dtype=torch.float)
    predicted_positive = matrix.sum(dim=0).to(dtype=torch.float)
    actual_positive = matrix.sum(dim=1).to(dtype=torch.float)
    precision = _safe_divide(true_positive, predicted_positive)
    recall = _safe_divide(true_positive, actual_positive)
    f1 = _safe_divide(2 * precision * recall, precision + recall)
    if average == "micro":
        micro_true = true_positive.sum()
        micro_predicted = predicted_positive.sum()
        micro_actual = actual_positive.sum()
        micro_precision = (micro_true / micro_predicted).item() if micro_predicted > 0 else 0.0
        micro_recall = (micro_true / micro_actual).item() if micro_actual > 0 else 0.0
        micro_f1 = 0.0 if micro_precision + micro_recall == 0 else 2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        return {"precision": micro_precision, "recall": micro_recall, "f1": micro_f1}
    if average == "weighted":
        weights = actual_positive
        total = weights.sum().clamp(min=1)
        return {
            "precision": (precision * weights).sum().item() / total.item(),
            "recall": (recall * weights).sum().item() / total.item(),
            "f1": (f1 * weights).sum().item() / total.item(),
        }
    if average != "macro":
        raise ValueError("average must be 'macro', 'micro', or 'weighted'.")
    return {"precision": precision.mean().item(), "recall": recall.mean().item(), "f1": f1.mean().item()}


def multiclass_metrics(logits: torch.Tensor, targets: torch.Tensor, average: str = "macro") -> dict[str, float | torch.Tensor]:
    predictions = multiclass_predictions(logits)
    num_classes = logits.size(-1)
    matrix = confusion_matrix(predictions, targets, num_classes)
    scores = scores_from_confusion(matrix, average=average)
    scores["accuracy"] = accuracy_from_predictions(predictions, targets)
    scores["confusion_matrix"] = matrix
    scores["average"] = average
    return scores


def multilabel_metrics(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5, average: str = "macro") -> dict[str, float]:
    """Metrics for independent labels. ``targets`` is float or bool with shape ``(N, K)``."""

    predictions = multilabel_predictions(logits, threshold=threshold)
    targets_bool = targets.to(dtype=torch.bool)
    if predictions.ndim == 1:
        predictions = predictions.unsqueeze(-1)
        targets_bool = targets_bool.unsqueeze(-1)
    true_positive = (predictions & targets_bool).sum(dim=0).to(dtype=torch.float)
    predicted_positive = predictions.sum(dim=0).to(dtype=torch.float)
    actual_positive = targets_bool.sum(dim=0).to(dtype=torch.float)
    precision = _safe_divide(true_positive, predicted_positive)
    recall = _safe_divide(true_positive, actual_positive)
    f1 = _safe_divide(2 * precision * recall, precision + recall)
    accuracy = (predictions == targets_bool).float().mean().item()
    if average == "micro":
        micro_true = true_positive.sum()
        micro_predicted = predicted_positive.sum()
        micro_actual = actual_positive.sum()
        micro_precision = (micro_true / micro_predicted).item() if micro_predicted > 0 else 0.0
        micro_recall = (micro_true / micro_actual).item() if micro_actual > 0 else 0.0
        micro_f1 = 0.0 if micro_precision + micro_recall == 0 else 2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        return {"accuracy": accuracy, "precision": micro_precision, "recall": micro_recall, "f1": micro_f1, "average": average, "threshold": threshold}
    if average == "weighted":
        weights = actual_positive
        total = weights.sum().clamp(min=1)
        return {
            "accuracy": accuracy,
            "precision": (precision * weights).sum().item() / total.item(),
            "recall": (recall * weights).sum().item() / total.item(),
            "f1": (f1 * weights).sum().item() / total.item(),
            "average": average,
            "threshold": threshold,
        }
    return {
        "accuracy": accuracy,
        "precision": precision.mean().item(),
        "recall": recall.mean().item(),
        "f1": f1.mean().item(),
        "average": average,
        "threshold": threshold,
    }


def binary_metrics(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> dict[str, float]:
    """Metrics for one logit per example. Positive class is the thresholded sigmoid."""

    predictions = binary_predictions(logits, threshold=threshold).to(dtype=torch.long).view(-1)
    targets_long = targets.to(dtype=torch.long).view(-1)
    matrix = confusion_matrix(predictions, targets_long, num_classes=2)
    true_positive = matrix[1, 1].item()
    false_positive = matrix[0, 1].item()
    false_negative = matrix[1, 0].item()
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {
        "accuracy": accuracy_from_predictions(predictions, targets_long),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "threshold": threshold,
        "confusion_matrix": matrix,
    }
