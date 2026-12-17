"""One training loop shared by every classification notebook."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import nn
from torch.utils.data import DataLoader

from co3133.models.classifier import call_component


@dataclass
class FitResult:
    """History collected by ``fit`` and the weights with the lowest validation loss."""

    history: dict[str, list] = field(default_factory=dict)
    best_state_dict: dict | None = None
    best_val_loss: float = float("inf")


def unpack_batch(batch):
    if isinstance(batch, dict):
        return batch["x"], batch["y"], batch.get("mask"), batch.get("lengths")
    if len(batch) == 2:
        x, y = batch
        return x, y, None, None
    if len(batch) == 3:
        x, y, extra = batch
        return x, y, extra, None
    x, y, mask, lengths = batch[:4]
    return x, y, mask, lengths


def _move(x, y, mask, lengths, device: torch.device):
    x = x.to(device)
    y = y.to(device)
    if mask is not None:
        mask = mask.to(device)
    if lengths is not None:
        lengths = lengths.to(device)
    return x, y, mask, lengths


def _match_targets(logits: torch.Tensor, targets: torch.Tensor, criterion: nn.Module) -> torch.Tensor:
    if isinstance(criterion, nn.BCEWithLogitsLoss):
        targets = targets.to(dtype=logits.dtype)
        if logits.ndim == 2 and targets.ndim == 1:
            targets = targets.unsqueeze(1)
    if isinstance(criterion, nn.CrossEntropyLoss) and targets.dtype != torch.long:
        targets = targets.long()
    return targets


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_batches: int | None = None,
) -> float:
    model.train()
    total = 0.0
    seen = 0
    for step, batch in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        x, y, mask, lengths = _move(*unpack_batch(batch), device)
        optimizer.zero_grad(set_to_none=True)
        logits = call_component(model, x, mask, lengths)
        y = _match_targets(logits, y, criterion)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        count = y.size(0)
        total += loss.item() * count
        seen += count
    return total / max(seen, 1)


def validate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    metric_fn=None,
    max_batches: int | None = None,
) -> tuple[float, dict]:
    model.eval()
    total = 0.0
    seen = 0
    logits_all = []
    targets_all = []
    with torch.inference_mode():
        for step, batch in enumerate(loader):
            if max_batches is not None and step >= max_batches:
                break
            x, y, mask, lengths = _move(*unpack_batch(batch), device)
            logits = call_component(model, x, mask, lengths)
            y = _match_targets(logits, y, criterion)
            loss = criterion(logits, y)
            count = y.size(0)
            total += loss.item() * count
            seen += count
            logits_all.append(logits.detach().cpu())
            targets_all.append(y.detach().cpu())
    metrics = {}
    if metric_fn is not None and logits_all:
        metrics = metric_fn(torch.cat(logits_all), torch.cat(targets_all))
    return total / max(seen, 1), metrics


def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device, max_batches: int | None = None):
    """Run the model and return CPU logits and targets. This is inference, not training."""

    model.eval()
    logit_rows = []
    target_rows = []
    with torch.inference_mode():
        for step, batch in enumerate(loader):
            if max_batches is not None and step >= max_batches:
                break
            x, y, mask, lengths = _move(*unpack_batch(batch), device)
            logit_rows.append(call_component(model, x, mask, lengths).detach().cpu())
            target_rows.append(y.detach().cpu())
    return torch.cat(logit_rows), torch.cat(target_rows)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    epochs: int = 10,
    device: torch.device | None = None,
    scheduler=None,
    early_stopping_patience: int | None = None,
    metric_fn=None,
    max_batches: int | None = None,
) -> FitResult:
    """Train ``model`` and restore the weights with the lowest validation loss.

    The returned history stores one training loss, validation loss, and metric
    dictionary per completed epoch. Checkpoints stay in memory.
    """

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    history: dict[str, list] = {"train_loss": [], "val_loss": [], "val_metrics": []}
    best_loss = float("inf")
    best_state = None
    stale = 0
    for _epoch in range(epochs):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, max_batches=max_batches)
        val_loss, metrics = validate_epoch(model, val_loader, criterion, device, metric_fn=metric_fn, max_batches=max_batches)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_metrics"].append(metrics)
        if scheduler is not None:
            scheduler.step()
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if early_stopping_patience is not None and stale >= early_stopping_patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return FitResult(history=history, best_state_dict=best_state, best_val_loss=best_loss)
