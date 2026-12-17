"""MNIST loaders. The validation split is cut from the official training set."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, transforms


MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)


def mnist_transform() -> transforms.Compose:
    return transforms.Compose([transforms.ToTensor(), transforms.Normalize(MNIST_MEAN, MNIST_STD)])


def mnist_datasets(data_dir: str | Path = "data", val_ratio: float = 0.1, seed: int = 0):
    """Return train, validation, and official test datasets.

    Validation images are removed from the training split. The test split is untouched.
    """

    if not 0 < val_ratio < 1:
        raise ValueError("val_ratio must be between 0 and 1.")
    root = Path(data_dir)
    train_full = datasets.MNIST(root=root, train=True, download=True, transform=mnist_transform())
    test_set = datasets.MNIST(root=root, train=False, download=True, transform=mnist_transform())
    val_size = int(len(train_full) * val_ratio)
    train_size = len(train_full) - val_size
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(train_full, [train_size, val_size], generator=generator)
    return train_set, val_set, test_set


def mnist_loaders(
    data_dir: str | Path = "data",
    batch_size: int = 128,
    val_ratio: float = 0.1,
    seed: int = 0,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_set, val_set, test_set = mnist_datasets(data_dir=data_dir, val_ratio=val_ratio, seed=seed)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader


def zero_versus_rest(labels: torch.Tensor) -> torch.Tensor:
    """Teaching target: digit 0 is the positive class. Shape ``(N, 1)``."""

    return (labels == 0).to(dtype=torch.float).unsqueeze(1)


def teaching_multilabels(labels: torch.Tensor) -> torch.Tensor:
    """Three labels derived from a digit, for the multilabel lesson only.

    The columns are: is even, is greater than 4, is zero.
    These are not the original MNIST task.
    """

    even = (labels % 2 == 0).to(dtype=torch.float)
    greater = (labels > 4).to(dtype=torch.float)
    zero = (labels == 0).to(dtype=torch.float)
    return torch.stack([even, greater, zero], dim=1)


class MappedLabels(Dataset):
    """Apply a function to each label while keeping the original input."""

    def __init__(self, dataset: Dataset, label_fn) -> None:
        self.dataset = dataset
        self.label_fn = label_fn

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        image, label = self.dataset[index]
        return image, self.label_fn(label)


def as_zero_versus_rest(label) -> torch.Tensor:
    return zero_versus_rest(torch.tensor([label])).view(-1)


def as_teaching_multilabel(label) -> torch.Tensor:
    return teaching_multilabels(torch.tensor([label])).view(-1)
