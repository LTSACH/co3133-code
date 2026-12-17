"""Tokenization and vocabulary built only from training text."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import re

import torch

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


@dataclass
class Vocabulary:
    stoi: dict[str, int] = field(default_factory=dict)
    itos: list[str] = field(default_factory=lambda: ["<pad>", "<unk>"])

    def __post_init__(self) -> None:
        if not self.stoi:
            self.stoi = {token: index for index, token in enumerate(self.itos)}

    @property
    def pad_idx(self) -> int:
        return self.stoi["<pad>"]

    @property
    def unk_idx(self) -> int:
        return self.stoi["<unk>"]

    def add(self, token: str) -> None:
        if token not in self.stoi:
            self.stoi[token] = len(self.itos)
            self.itos.append(token)

    def encode(self, tokens: list[str]) -> list[int]:
        return [self.stoi.get(token, self.unk_idx) for token in tokens]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"itos": self.itos}), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        itos = json.loads(Path(path).read_text(encoding="utf-8"))["itos"]
        vocab = cls(itos=itos)
        vocab.stoi = {token: index for index, token in enumerate(itos)}
        return vocab


def build_vocabulary(texts: list[str], min_freq: int = 2, max_size: int = 5000) -> Vocabulary:
    counts: dict[str, int] = {}
    for text in texts:
        for token in tokenize(text):
            counts[token] = counts.get(token, 0) + 1
    ranked = sorted((count, token) for token, count in counts.items() if count >= min_freq)
    ranked.sort(key=lambda item: (-item[0], item[1]))
    vocab = Vocabulary()
    for _count, token in ranked:
        if len(vocab.itos) >= max_size:
            break
        vocab.add(token)
    return vocab


def encode_text(text: str, vocab: Vocabulary, max_length: int) -> tuple[list[int], int]:
    ids = vocab.encode(tokenize(text))[:max_length]
    return ids, len(ids)


def pad_sequences(sequences: list[list[int]], pad_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if not sequences:
        raise ValueError("Cannot pad an empty list of sequences.")
    width = max(len(sequence) for sequence in sequences)
    width = max(width, 1)
    tokens = torch.full((len(sequences), width), pad_idx, dtype=torch.long)
    mask = torch.zeros(len(sequences), width, dtype=torch.long)
    lengths = torch.zeros(len(sequences), dtype=torch.long)
    for row, sequence in enumerate(sequences):
        if not sequence:
            continue
        length = len(sequence)
        tokens[row, :length] = torch.tensor(sequence, dtype=torch.long)
        mask[row, :length] = 1
        lengths[row] = length
    return tokens, mask, lengths
