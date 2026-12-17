"""Synthetic checks for the classification components. These tests do not download data."""

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from co3133.data.bbc_news import prepare_bbc_news
from co3133.data.text_processing import Vocabulary, build_vocabulary, pad_sequences
from co3133.evaluation.decisions import binary_predictions, multiclass_predictions, multilabel_predictions
from co3133.evaluation.metrics import binary_metrics, multiclass_metrics, multilabel_metrics
from co3133.models.adapters import BagOfWords, FlattenAdapter, PatchEmbedding, TimeSeriesProjection, TokenEmbedding
from co3133.models.aggregation import (
    AttentionPooling,
    CLSTokenSelection,
    FlattenAggregation,
    GlobalAveragePooling,
    LastValidState,
    MaxPooling,
    MeanPooling,
)
from co3133.models.classifier import Classifier
from co3133.models.encoders import CNNEncoder, GRUEncoder, LSTMEncoder, MLPEncoder, RNNEncoder, TransformerEncoder
from co3133.models.heads import LinearHead
from co3133.training.trainer import fit, train_epoch, validate_epoch


def test_classifier_forward_returns_logits():
    model = Classifier(
        adapter=FlattenAdapter(),
        encoder=nn.Identity(),
        aggregation=nn.Identity(),
        head=nn.Linear(12, 3),
    )
    logits = model(torch.randn(4, 3, 2, 2))
    assert logits.shape == (4, 3)


def test_linear_mlp_and_cnn_classifiers():
    images = torch.randn(2, 1, 28, 28)
    linear = Classifier(nn.Flatten(start_dim=1), nn.Identity(), nn.Identity(), nn.Linear(784, 10))
    mlp = Classifier(nn.Flatten(start_dim=1), MLPEncoder(784, 32), nn.Identity(), nn.Linear(32, 10))
    cnn = Classifier(nn.Identity(), CNNEncoder(1, 16), GlobalAveragePooling(), nn.Linear(16, 10))
    assert linear(images).shape == (2, 10)
    assert mlp(images).shape == (2, 10)
    assert cnn(images).shape == (2, 10)
    assert CNNEncoder(1, 16)(images).shape == (2, 16, 7, 7)


def test_patch_and_token_embedding_shapes():
    images = torch.randn(2, 1, 28, 28)
    patches = PatchEmbedding(image_size=28, patch_size=7, in_channels=1, embed_dim=32)(images)
    assert patches.shape == (2, 16, 32)
    tokens = torch.randint(0, 20, (2, 9))
    embedded = TokenEmbedding(20, 32)(tokens)
    assert embedded.shape == (2, 9, 32)
    series = TimeSeriesProjection(5, 8)(torch.randn(2, 6, 5))
    assert series.shape == (2, 6, 8)


def test_patch_embedding_rejects_incompatible_sizes():
    try:
        PatchEmbedding(image_size=28, patch_size=6)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_transformer_and_recurrent_shapes():
    sequence = torch.randn(2, 5, 16)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]])
    assert TransformerEncoder(16, num_heads=4, num_layers=1, max_len=8)(sequence, mask=mask).shape == (2, 5, 16)
    with_cls = TransformerEncoder(16, num_heads=4, num_layers=1, max_len=8, prepend_cls=True)(sequence, mask=mask)
    assert with_cls.shape == (2, 6, 16)
    assert LSTMEncoder(16, 12)(sequence, mask=mask).shape == (2, 5, 12)
    assert GRUEncoder(16, 12)(sequence, lengths=mask.sum(dim=1)).shape == (2, 5, 12)
    assert RNNEncoder(16, 12)(sequence, mask=mask).shape == (2, 5, 12)


def test_aggregation_shapes_and_padding():
    features = torch.tensor(
        [
            [[1.0, 0.0], [3.0, 0.0], [99.0, 99.0]],
            [[2.0, 2.0], [4.0, 0.0], [6.0, 0.0]],
        ]
    )
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    mean = MeanPooling()(features, mask=mask)
    assert torch.allclose(mean[0], torch.tensor([2.0, 0.0]))
    assert MaxPooling()(features, mask=mask)[0, 0].item() == 3.0
    last = LastValidState()(features, mask=mask)
    assert torch.allclose(last[0], torch.tensor([3.0, 0.0]))
    assert CLSTokenSelection()(features).shape == (2, 2)
    assert AttentionPooling(2)(features, mask=mask).shape == (2, 2)
    maps = torch.randn(2, 4, 3, 3)
    assert GlobalAveragePooling()(maps).shape == (2, 4)
    assert FlattenAggregation()(maps).shape == (2, 36)


def test_losses_and_decisions():
    binary_logits = torch.tensor([[2.0], [-2.0]])
    binary_targets = torch.tensor([[1.0], [0.0]])
    assert nn.BCEWithLogitsLoss()(binary_logits, binary_targets).ndim == 0
    assert binary_predictions(binary_logits).tolist() == [[True], [False]]
    class_logits = torch.tensor([[0.1, 2.0, 0.0], [3.0, 0.0, 0.2]])
    class_targets = torch.tensor([1, 0])
    assert nn.CrossEntropyLoss()(class_logits, class_targets).ndim == 0
    assert multiclass_predictions(class_logits).tolist() == [1, 0]
    label_logits = torch.tensor([[2.0, -2.0], [-2.0, 2.0]])
    label_targets = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    assert nn.BCEWithLogitsLoss()(label_logits, label_targets).ndim == 0
    assert multilabel_predictions(label_logits).tolist() == [[True, False], [False, True]]
    assert multiclass_metrics(class_logits, class_targets)["accuracy"] == 1.0
    assert binary_metrics(binary_logits, binary_targets)["accuracy"] == 1.0
    assert multilabel_metrics(label_logits, label_targets)["f1"] == 1.0


def test_bow_ignores_padding():
    counts = BagOfWords(vocab_size=5, padding_idx=0)(torch.tensor([[1, 1, 0], [2, 0, 0]]))
    assert counts.shape == (2, 5)
    assert counts[0, 0].item() == 0.0
    assert torch.isclose(counts[0, 1], torch.tensor(1.0))


def test_vocabulary_is_fit_on_training_text_only():
    vocab = build_vocabulary(["alpha alpha beta", "alpha gamma"], min_freq=2, max_size=10)
    assert "alpha" in vocab.stoi
    assert "beta" not in vocab.stoi
    tokens, mask, lengths = pad_sequences([[1, 2], [3]], pad_idx=0)
    assert tokens.tolist() == [[1, 2], [3, 0]]
    assert mask.tolist() == [[1, 1], [1, 0]]
    assert lengths.tolist() == [2, 1]
    assert Vocabulary().pad_idx == 0 and Vocabulary().unk_idx == 1


def test_bbc_preparation_uses_a_frame_without_downloading():
    import pandas as pd

    frame = pd.DataFrame(
        {
            "Text": ["alpha beta", "alpha beta", "gamma delta", "gamma delta", None, " "],
            "Category": ["sport", "sport", "tech", "tech", "sport", "tech"],
        }
    )
    data = prepare_bbc_news(frame, batch_size=2, max_length=8, min_freq=1, max_vocab_size=20, seed=0)
    assert data.text_column == "Text"
    assert data.label_column == "Category"
    assert set(data.index_to_label) == {"sport", "tech"}
    batch = next(iter(data.train_loader))
    tokens, labels, mask, lengths = batch
    assert tokens.ndim == 2 and mask.shape == tokens.shape
    assert labels.ndim == 1 and lengths.shape[0] == tokens.shape[0]


def test_train_and_validate_one_batch():
    images = torch.randn(8, 1, 8, 8)
    labels = torch.randint(0, 3, (8,))
    loader = DataLoader(TensorDataset(images, labels), batch_size=4)
    model = Classifier(nn.Flatten(1), nn.Identity(), nn.Identity(), LinearHead(64, 3))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    device = torch.device("cpu")
    loss = train_epoch(model, loader, criterion, optimizer, device, max_batches=1)
    val_loss, metrics = validate_epoch(
        model,
        loader,
        criterion,
        device,
        metric_fn=lambda logits, targets: {"accuracy": multiclass_metrics(logits, targets)["accuracy"]},
        max_batches=1,
    )
    assert loss > 0 and val_loss > 0
    result = fit(model, loader, loader, criterion, optimizer, epochs=1, device=device, max_batches=1)
    assert len(result.history["train_loss"]) == 1
    assert "accuracy" in metrics


def test_mamba_is_optional():
    from co3133.models.encoders import MambaEncoder

    try:
        import mamba_ssm  # noqa: F401
    except ImportError:
        try:
            MambaEncoder(8)
        except ImportError as exc:
            assert "mamba-ssm" in str(exc)
            return
        raise AssertionError("MambaEncoder should explain the missing optional package.")
