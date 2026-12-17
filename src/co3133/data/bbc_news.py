"""BBC News text classification data. The CSV is downloaded once and cached."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from co3133.data.text_processing import Vocabulary, build_vocabulary, encode_text, pad_sequences

DRIVE_FILE_ID = "1Rn5yjsOpA6MGNvFnmarIcD3Bb2u2wniO"
TEXT_CANDIDATES = ("text", "content", "article", "news", "description", "story")
LABEL_CANDIDATES = ("category", "label", "type", "topic", "class")


class EncodedTextDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], vocab: Vocabulary, max_length: int) -> None:
        self.vocab = vocab
        self.labels = list(labels)
        self.encoded: list[list[int]] = []
        self.lengths: list[int] = []
        for text in texts:
            ids, length = encode_text(text, vocab, max_length)
            self.encoded.append(ids)
            self.lengths.append(length)

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, index: int):
        return self.encoded[index], self.labels[index]


def collate_text(batch, pad_idx: int):
    sequences, labels = zip(*batch)
    tokens, mask, lengths = pad_sequences(list(sequences), pad_idx=pad_idx)
    return tokens, torch.tensor(labels, dtype=torch.long), mask, lengths


def detect_columns(frame: pd.DataFrame, text_column: str | None = None, label_column: str | None = None) -> tuple[str, str]:
    lookup = {str(column).strip().lower(): column for column in frame.columns}
    if text_column is None:
        text_column = next((lookup[name] for name in TEXT_CANDIDATES if name in lookup), None)
    if label_column is None:
        label_column = next((lookup[name] for name in LABEL_CANDIDATES if name in lookup), None)
    if text_column not in frame.columns or label_column not in frame.columns:
        raise ValueError(
            f"Could not find the text and category columns in {list(frame.columns)}. "
            "Pass text_column and label_column explicitly."
        )
    return text_column, label_column


def download_bbc_news(path: str | Path = "data/bbc-news.csv", file_id: str = DRIVE_FILE_ID) -> Path:
    destination = Path(path)
    if destination.exists() and destination.stat().st_size > 0:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        import gdown

        downloaded = gdown.download(id=file_id, output=str(destination), quiet=False)
    except Exception as exc:
        raise RuntimeError(
            f"Could not download bbc-news.csv from Google Drive file id {file_id}. "
            "This tutorial does not replace BBC News with another dataset."
        ) from exc
    if not downloaded or not destination.exists() or destination.stat().st_size == 0:
        raise RuntimeError(
            f"The BBC News download did not produce {destination} (Google Drive file id {file_id}). "
            "This tutorial does not replace BBC News with another dataset."
        )
    return destination


def _stratified_parts(frame: pd.DataFrame, label_column: str, seed: int, train_ratio: float, val_ratio: float):
    generator = torch.Generator().manual_seed(seed)
    train_rows = []
    val_rows = []
    test_rows = []
    for _category, group in frame.groupby(label_column, sort=False):
        order = torch.randperm(len(group), generator=generator).tolist()
        shuffled = group.iloc[order]
        count = len(shuffled)
        train_count = int(count * train_ratio)
        val_count = int(count * val_ratio)
        if train_count == 0 and count > 0:
            train_count = 1
        train_rows.append(shuffled.iloc[:train_count])
        val_rows.append(shuffled.iloc[train_count : train_count + val_count])
        test_rows.append(shuffled.iloc[train_count + val_count :])
    return pd.concat(train_rows), pd.concat(val_rows), pd.concat(test_rows)


@dataclass
class BBCNewsData:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    vocab: Vocabulary
    label_to_index: dict[str, int]
    index_to_label: list[str]
    text_column: str
    label_column: str
    train_size: int
    val_size: int
    test_size: int
    distribution: dict[str, int]
    examples: list[dict[str, str]]
    train_lengths: list[int]


def prepare_bbc_news(
    frame: pd.DataFrame,
    text_column: str | None = None,
    label_column: str | None = None,
    batch_size: int = 32,
    max_length: int = 80,
    min_freq: int = 2,
    max_vocab_size: int = 4000,
    seed: int = 0,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
) -> BBCNewsData:
    """Clean a BBC News table, fit the vocabulary on the training texts, and build loaders.

    Each batch is ``(token_ids, labels, mask, lengths)``. Mask entries are 1 for real tokens.
    """

    text_column, label_column = detect_columns(frame, text_column, label_column)
    cleaned = frame[[text_column, label_column]].copy()
    cleaned[text_column] = cleaned[text_column].astype("string")
    cleaned[label_column] = cleaned[label_column].astype("string")
    cleaned = cleaned.dropna()
    cleaned = cleaned[cleaned[text_column].str.strip().ne("")]
    cleaned = cleaned[cleaned[label_column].str.strip().ne("")]
    if cleaned.empty:
        raise ValueError("BBC News has no rows after dropping missing text and labels.")
    train_frame, val_frame, test_frame = _stratified_parts(cleaned, label_column, seed, train_ratio, val_ratio)
    labels = sorted(cleaned[label_column].unique())
    label_to_index = {label: index for index, label in enumerate(labels)}
    vocab = build_vocabulary(train_frame[text_column].tolist(), min_freq=min_freq, max_size=max_vocab_size)

    def make_loader(part: pd.DataFrame, shuffle: bool) -> tuple[DataLoader, EncodedTextDataset]:
        dataset = EncodedTextDataset(
            part[text_column].tolist(),
            [label_to_index[label] for label in part[label_column].tolist()],
            vocab,
            max_length,
        )
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            collate_fn=lambda batch: collate_text(batch, vocab.pad_idx),
        )
        return loader, dataset

    train_loader, train_set = make_loader(train_frame, True)
    val_loader, _val_set = make_loader(val_frame, False)
    test_loader, _test_set = make_loader(test_frame, False)
    distribution = {str(label): int(count) for label, count in cleaned[label_column].value_counts().sort_index().items()}
    examples = [
        {"text": str(row[text_column]), "category": str(row[label_column])}
        for _index, row in train_frame.head(3).iterrows()
    ]
    return BBCNewsData(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        vocab=vocab,
        label_to_index=label_to_index,
        index_to_label=labels,
        text_column=text_column,
        label_column=label_column,
        train_size=len(train_frame),
        val_size=len(val_frame),
        test_size=len(test_frame),
        distribution=distribution,
        examples=examples,
        train_lengths=train_set.lengths,
    )


def load_bbc_news(data_dir: str | Path = "data", **kwargs) -> BBCNewsData:
    path = download_bbc_news(Path(data_dir) / "bbc-news.csv")
    frame = pd.read_csv(path)
    return prepare_bbc_news(frame, **kwargs)
