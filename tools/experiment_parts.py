"""Experiment notebooks and the course-site tutorial catalog."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT.parent / "co3133" / "_data" / "tutorials.yml"
BLOB = "https://github.com/ltsach/co3133-code/blob/main"
COLAB = "https://colab.research.google.com/github/ltsach/co3133-code/blob/main"

SECTIONS = [
    {
        "id": "fundamentals",
        "title": "Fundamentals",
        "title_vi": "Nền tảng",
        "lede": "Binary, multi-class, and multi-label decisions, with the loss and the metric that match each one.",
        "notebooks": [
            ("samples/classification/01_fundamentals/01_binary_classification.ipynb", "Binary classification", "src/co3133/data/mnist.py"),
            ("samples/classification/01_fundamentals/02_multiclass_classification.ipynb", "Multi-class classification", "src/co3133/models/classifier.py"),
            ("samples/classification/01_fundamentals/03_multilabel_classification.ipynb", "Multi-label classification", "src/co3133/data/mnist.py"),
            ("samples/classification/01_fundamentals/04_logits_and_probabilities.ipynb", "Logits and probabilities", "src/co3133/evaluation/decisions.py"),
            ("samples/classification/01_fundamentals/05_loss_functions.ipynb", "Loss functions", "src/co3133/training/trainer.py"),
            ("samples/classification/01_fundamentals/06_evaluation_metrics.ipynb", "Evaluation metrics", "src/co3133/evaluation/metrics.py"),
        ],
    },
    {
        "id": "architecture",
        "title": "Model architecture",
        "title_vi": "Kiến trúc mô hình",
        "lede": "The shared path from an input adapter to logits, including a linear classifier and an MLP.",
        "notebooks": [
            ("samples/classification/02_model_architecture/01_classification_architecture.ipynb", "Classification architecture", "src/co3133/models/classifier.py"),
            ("samples/classification/02_model_architecture/02_linear_classifier.ipynb", "Linear classifier", "src/co3133/models/classifier.py"),
            ("samples/classification/02_model_architecture/03_composable_classifier.ipynb", "Composable classifier", "src/co3133/training/trainer.py"),
        ],
    },
    {
        "id": "adapters",
        "title": "Input adapters",
        "title_vi": "Adapter đầu vào",
        "lede": "How a vector, an image, a patch grid, a token sequence, or a time series enters the model.",
        "notebooks": [
            ("samples/classification/03_input_adapters/01_vector_adapter.ipynb", "Vector adapter", "src/co3133/models/adapters.py"),
            ("samples/classification/03_input_adapters/02_image_adapter.ipynb", "Image adapter", "src/co3133/models/adapters.py"),
            ("samples/classification/03_input_adapters/03_patch_embedding.ipynb", "Patch embedding", "src/co3133/models/adapters.py"),
            ("samples/classification/03_input_adapters/04_token_embedding.ipynb", "Token embedding", "src/co3133/models/adapters.py"),
            ("samples/classification/03_input_adapters/05_time_series_projection.ipynb", "Time-series projection", "src/co3133/models/adapters.py"),
        ],
    },
    {
        "id": "encoders",
        "title": "Feature encoders",
        "title_vi": "Bộ mã hóa đặc trưng",
        "lede": "Linear, MLP, CNN, recurrent, and Transformer encoders. Mamba is optional.",
        "notebooks": [
            ("samples/classification/04_feature_encoders/01_linear_encoder.ipynb", "Linear encoder", "src/co3133/models/encoders.py"),
            ("samples/classification/04_feature_encoders/02_mlp_encoder.ipynb", "MLP encoder", "src/co3133/models/encoders.py"),
            ("samples/classification/04_feature_encoders/03_cnn_encoder.ipynb", "CNN encoder", "src/co3133/models/encoders.py"),
            ("samples/classification/04_feature_encoders/04_rnn_encoder.ipynb", "RNN encoder", "src/co3133/models/encoders.py"),
            ("samples/classification/04_feature_encoders/05_lstm_encoder.ipynb", "LSTM encoder", "src/co3133/models/encoders.py"),
            ("samples/classification/04_feature_encoders/06_gru_encoder.ipynb", "GRU encoder", "src/co3133/models/encoders.py"),
            ("samples/classification/04_feature_encoders/07_transformer_encoder.ipynb", "Transformer encoder", "src/co3133/models/encoders.py"),
            ("samples/classification/04_feature_encoders/08_mamba_encoder.ipynb", "Mamba encoder", "src/co3133/models/encoders.py"),
        ],
    },
    {
        "id": "aggregation",
        "title": "Feature aggregation",
        "title_vi": "Gộp đặc trưng",
        "lede": "How a map or a sequence becomes the vector the classification head reads.",
        "notebooks": [
            ("samples/classification/05_feature_aggregation/01_identity.ipynb", "Identity", "src/co3133/models/aggregation.py"),
            ("samples/classification/05_feature_aggregation/02_flatten.ipynb", "Flatten", "src/co3133/models/aggregation.py"),
            ("samples/classification/05_feature_aggregation/03_global_average_pooling.ipynb", "Global average pooling", "src/co3133/models/aggregation.py"),
            ("samples/classification/05_feature_aggregation/04_mean_max_pooling.ipynb", "Mean and max pooling", "src/co3133/models/aggregation.py"),
            ("samples/classification/05_feature_aggregation/05_last_valid_state.ipynb", "Last valid state", "src/co3133/models/aggregation.py"),
            ("samples/classification/05_feature_aggregation/06_cls_token.ipynb", "CLS token", "src/co3133/models/aggregation.py"),
            ("samples/classification/05_feature_aggregation/07_attention_pooling.ipynb", "Attention pooling", "src/co3133/models/aggregation.py"),
        ],
    },
    {
        "id": "heads",
        "title": "Classification heads",
        "title_vi": "Đầu phân loại",
        "lede": "A head returns logits. The loss and the decision rule stay outside the head.",
        "notebooks": [
            ("samples/classification/06_classification_heads/01_linear_head.ipynb", "Linear head", "src/co3133/models/heads.py"),
            ("samples/classification/06_classification_heads/02_binary_classification.ipynb", "Binary head", "src/co3133/evaluation/decisions.py"),
            ("samples/classification/06_classification_heads/03_multiclass_classification.ipynb", "Multi-class head", "src/co3133/evaluation/decisions.py"),
            ("samples/classification/06_classification_heads/04_multilabel_classification.ipynb", "Multi-label head", "src/co3133/evaluation/decisions.py"),
        ],
    },
    {
        "id": "experiments",
        "title": "Experiments",
        "title_vi": "Thí nghiệm",
        "lede": "Full MNIST and BBC News runs. Every model uses the shared training loop and the same split.",
        "notebooks": [
            ("samples/classification/07_experiments/01_mnist_linear.ipynb", "MNIST linear", "src/co3133/models/classifier.py"),
            ("samples/classification/07_experiments/02_mnist_mlp.ipynb", "MNIST MLP", "src/co3133/models/encoders.py"),
            ("samples/classification/07_experiments/03_mnist_cnn.ipynb", "MNIST CNN", "src/co3133/models/encoders.py"),
            ("samples/classification/07_experiments/04_mnist_transformer.ipynb", "MNIST Transformer", "src/co3133/models/encoders.py"),
            ("samples/classification/07_experiments/05_mnist_model_comparison.ipynb", "MNIST comparison", "src/co3133/evaluation/metrics.py"),
            ("samples/classification/07_experiments/06_bbc_news_bow_mlp.ipynb", "BBC News bag of words", "src/co3133/models/adapters.py"),
            ("samples/classification/07_experiments/07_bbc_news_lstm.ipynb", "BBC News LSTM", "src/co3133/models/encoders.py"),
            ("samples/classification/07_experiments/08_bbc_news_gru.ipynb", "BBC News GRU", "src/co3133/models/encoders.py"),
            ("samples/classification/07_experiments/09_bbc_news_transformer.ipynb", "BBC News Transformer", "src/co3133/models/encoders.py"),
            ("samples/classification/07_experiments/10_bbc_news_model_comparison.ipynb", "BBC News comparison", "src/co3133/evaluation/metrics.py"),
        ],
    },
]


def experiments() -> None:
    from build_notebooks import code, md, opening, save

    def mnist_run(filename: str, title: str, vietnamese: str, problem: str, architecture: str, constructor: str) -> None:
        save(
            f"samples/classification/07_experiments/{filename}",
            opening(
                title,
                vietnamese,
                [
                    "Train one MNIST classifier for the teaching default of one epoch.",
                    "Watch training loss, validation loss, and validation accuracy.",
                    "Report the test split only after training has finished.",
                ],
            )
            + [
                md(f"## Problem definition\n\n{problem}\n\nThe official MNIST test split is held out. It is not used to choose the learning rate, the width, or a threshold."),
                md("## Dataset\n\nImages are `(1, 28, 28)`. Labels are digits 0–9. Validation is 10% of the official training set, with seed 0."),
                code(
                    """
import matplotlib.pyplot as plt

from co3133.data.mnist import mnist_loaders

BATCH_SIZE = 128
train_loader, val_loader, test_loader = mnist_loaders(data_dir="data", batch_size=BATCH_SIZE, seed=0)
images, labels = next(iter(train_loader))
print("batch", tuple(images.shape), "labels", labels[:8].tolist())
shown = (images[:8] * 0.3081 + 0.1307).clamp(0, 1)
figure, axes = plt.subplots(1, 8, figsize=(10, 1.6))
for axis, image, label in zip(axes, shown, labels[:8]):
    axis.imshow(image.squeeze().cpu(), cmap="gray")
    axis.set_title(str(int(label)))
    axis.axis("off")
figure.tight_layout()
plt.show()
"""
                ),
                md("## Data preprocessing\n\n`mnist_loaders` converts each image to a tensor and normalizes it with mean 0.1307 and standard deviation 0.3081. The display above undoes that normalization."),
                md("## Model architecture\n\n" + architecture),
                md("## Model configuration\n\n`EPOCHS = 1` is the teaching default so a fresh Colab session can finish. Raise it for a stronger comparison. The learning rate is 0.001."),
                code(constructor),
                code(
                    """
import time

from co3133.evaluation.metrics import multiclass_metrics
from co3133.training import fit
from co3133.utils.benchmark import count_parameters

def metric_fn(logits, targets):
    scores = multiclass_metrics(logits, targets, average="macro")
    return {
        "accuracy": scores["accuracy"],
        "precision_macro": scores["precision"],
        "recall_macro": scores["recall"],
        "f1_macro": scores["f1"],
    }

EPOCHS = 1
print("trainable parameters:", count_parameters(model))
started = time.perf_counter()
history = fit(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    criterion=nn.CrossEntropyLoss(),
    optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
    epochs=EPOCHS,
    device=device,
    metric_fn=metric_fn,
)
print("fit seconds:", round(time.perf_counter() - started, 2))
print("train loss:", history.history["train_loss"])
print("validation loss:", history.history["val_loss"])
print("validation metrics:", history.history["val_metrics"])
"""
                ),
                md("## Evaluation\n\nThe curves and the confusion matrix use the validation split. Macro averaging treats each digit equally."),
                code(
                    """
from co3133.evaluation.metrics import confusion_matrix, multiclass_metrics
from co3133.training import predict_loader

figure, axes = plt.subplots(1, 2, figsize=(8, 3))
axes[0].plot(history.history["train_loss"], marker="o", label="train")
axes[0].plot(history.history["val_loss"], marker="o", label="validation")
axes[0].set_xlabel("epoch")
axes[0].set_ylabel("loss")
axes[0].legend()
accuracies = [row["accuracy"] for row in history.history["val_metrics"]]
axes[1].plot(accuracies, marker="o")
axes[1].set_xlabel("epoch")
axes[1].set_ylabel("validation accuracy")
figure.tight_layout()
plt.show()

val_logits, val_targets = predict_loader(model, val_loader, device)
val_scores = multiclass_metrics(val_logits, val_targets, average="macro")
print("validation", {key: val_scores[key] for key in ("accuracy", "precision", "recall", "f1")})
print("macro averaging")
print(val_scores["confusion_matrix"])

test_logits, test_targets = predict_loader(model, test_loader, device)
test_scores = multiclass_metrics(test_logits, test_targets, average="macro")
print("test accuracy:", test_scores["accuracy"])
print("The test split was not used to choose hyperparameters.")
"""
                ),
                md("## Inference\n\n`argmax` turns logits into a digit. The probabilities are available separately through softmax."),
                code(
                    """
from co3133.evaluation.decisions import multiclass_predictions, softmax_probabilities

model.eval()
with torch.inference_mode():
    logits = model(images[:8].to(device))
print("predicted digits:", multiclass_predictions(logits).tolist())
print("true digits:", labels[:8].tolist())
print("first probability row:", softmax_probabilities(logits)[0].tolist())
"""
                ),
                md("## Exercises\n\n1. Raise `EPOCHS` and describe which curve you trust before looking at the test accuracy.\n2. Change one component and keep the other three fixed.\n3. Identify which digit the confusion matrix confuses most often on the validation split."),
            ],
        )

    mnist_run(
        "01_mnist_linear.ipynb",
        "MNIST linear classifier",
        "MNIST với bộ phân loại tuyến tính",
        "Assign each handwritten digit to one class from 0 to 9.",
        "Flatten is the adapter. The encoder and the aggregation are identities. The head is a linear map from 784 features to 10 logits.",
        """
from co3133.models.classifier import Classifier

model = Classifier(
    adapter=nn.Flatten(start_dim=1),
    encoder=nn.Identity(),
    aggregation=nn.Identity(),
    head=nn.Linear(784, 10),
)
""",
    )
    mnist_run(
        "02_mnist_mlp.ipynb",
        "MNIST MLP",
        "MNIST với MLP",
        "Assign each handwritten digit to one class from 0 to 9, using a learned hidden layer.",
        "Flatten is the adapter. `MLPEncoder` maps 784 features through a hidden width of 128. Aggregation is an identity. The head maps 128 features to 10 logits.",
        """
from co3133.models.classifier import Classifier
from co3133.models.encoders import MLPEncoder

model = Classifier(
    adapter=nn.Flatten(start_dim=1),
    encoder=MLPEncoder(in_features=784, hidden_dim=128),
    aggregation=nn.Identity(),
    head=nn.Linear(128, 10),
)
""",
    )
    mnist_run(
        "03_mnist_cnn.ipynb",
        "MNIST CNN",
        "MNIST với CNN",
        "Assign each handwritten digit to one class from 0 to 9, using local image features.",
        "The adapter keeps the image layout. `CNNEncoder` ends at 32 channels on a 7 by 7 map. Global average pooling returns 32 features. The lecture's wider setting is `out_channels=128` with `nn.Linear(128, 10)`; 32 keeps the teaching run lighter.",
        """
from co3133.models.aggregation import GlobalAveragePooling
from co3133.models.classifier import Classifier
from co3133.models.encoders import CNNEncoder

model = Classifier(
    adapter=nn.Identity(),
    encoder=CNNEncoder(in_channels=1, out_channels=32),
    aggregation=GlobalAveragePooling(),
    head=nn.Linear(32, 10),
)
""",
    )
    mnist_run(
        "04_mnist_transformer.ipynb",
        "MNIST Transformer",
        "MNIST với Transformer",
        "Assign each handwritten digit to one class from 0 to 9, using a sequence of image patches.",
        "Patch size 7 produces 16 patch vectors. The Transformer adds positions and returns the same length. Mean pooling summarizes the patches. Width 64 is the teaching default; use `embed_dim=128` when you want the wider lecture setting. A CLS summary is the alternative shown in the aggregation tutorial, and it must be prepended inside the encoder.",
        """
from co3133.models.adapters import PatchEmbedding
from co3133.models.aggregation import MeanPooling
from co3133.models.classifier import Classifier
from co3133.models.encoders import TransformerEncoder

model = Classifier(
    adapter=PatchEmbedding(image_size=28, patch_size=7, in_channels=1, embed_dim=64),
    encoder=TransformerEncoder(embed_dim=64, num_heads=4, num_layers=2, max_len=16),
    aggregation=MeanPooling(),
    head=nn.Linear(64, 10),
)
""",
    )

    save(
        "samples/classification/07_experiments/05_mnist_model_comparison.ipynb",
        opening(
            "MNIST model comparison",
            "So sánh mô hình trên MNIST",
            [
                "Train the linear, MLP, CNN, and Transformer classifiers on one split.",
                "Measure accuracy, macro precision, recall, F1, parameter count, training time, and inference time.",
                "Plot losses and print validation confusion matrices from those runs.",
            ],
        )
        + [
            md(
                """
## Problem definition

All four models predict digits 0–9. They share the seed, the split, the batch size, the learning rate, and the epoch count. The numbers printed by this notebook are measured here. They are not copied from another run.

## Dataset

Validation is 10% of the official MNIST training set, seed 0. The test split is reported once, after training.

## Data preprocessing

Images are normalized with mean 0.1307 and standard deviation 0.3081.

## Model architecture

| Model | Adapter | Encoder | Aggregation | Head |
|---|---|---|---|---|
| Linear | Flatten | Identity | Identity | Linear 784 to 10 |
| MLP | Flatten | MLP, hidden 128 | Identity | Linear 128 to 10 |
| CNN | Identity | CNN, 32 channels | Global average pooling | Linear 32 to 10 |
| Transformer | Patch embedding, patch 7, width 64 | Transformer, 2 layers | Mean pooling | Linear 64 to 10 |

## Model configuration

`EPOCHS = 1`, batch size 128, Adam learning rate 0.001. Raise `EPOCHS` before treating the table as a study of final accuracy. Inference time uses one validation batch, after a warmup, and synchronizes a GPU when one is present.
"""
            ),
            code(
                """
import time

import matplotlib.pyplot as plt
import pandas as pd

from co3133.data.mnist import mnist_loaders
from co3133.evaluation.metrics import multiclass_metrics
from co3133.models.adapters import PatchEmbedding
from co3133.models.aggregation import GlobalAveragePooling, MeanPooling
from co3133.models.classifier import Classifier
from co3133.models.encoders import CNNEncoder, MLPEncoder, TransformerEncoder
from co3133.training import fit, predict_loader
from co3133.utils.benchmark import benchmark_inference_ms, count_parameters

EPOCHS = 1
BATCH_SIZE = 128
train_loader, val_loader, test_loader = mnist_loaders(data_dir="data", batch_size=BATCH_SIZE, seed=0)

def metric_fn(logits, targets):
    scores = multiclass_metrics(logits, targets, average="macro")
    return {
        "accuracy": scores["accuracy"],
        "precision_macro": scores["precision"],
        "recall_macro": scores["recall"],
        "f1_macro": scores["f1"],
    }

def factories():
    return {
        "linear": lambda: Classifier(nn.Flatten(start_dim=1), nn.Identity(), nn.Identity(), nn.Linear(784, 10)),
        "mlp": lambda: Classifier(nn.Flatten(start_dim=1), MLPEncoder(784, 128), nn.Identity(), nn.Linear(128, 10)),
        "cnn": lambda: Classifier(nn.Identity(), CNNEncoder(1, 32), GlobalAveragePooling(), nn.Linear(32, 10)),
        "transformer": lambda: Classifier(
            PatchEmbedding(28, 7, 1, 64),
            TransformerEncoder(64, num_heads=4, num_layers=2, max_len=16),
            MeanPooling(),
            nn.Linear(64, 10),
        ),
    }

rows = []
histories = {}
probe = next(iter(val_loader))[0]
for name, factory in factories().items():
    current = factory()
    started = time.perf_counter()
    history = fit(
        model=current,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=nn.CrossEntropyLoss(),
        optimizer=torch.optim.Adam(current.parameters(), lr=1e-3),
        epochs=EPOCHS,
        device=device,
        metric_fn=metric_fn,
    )
    duration = time.perf_counter() - started
    histories[name] = history
    scores = history.history["val_metrics"][-1]
    latency = benchmark_inference_ms(current, probe, device)
    test_logits, test_targets = predict_loader(current, test_loader, device)
    rows.append(
        {
            "model": name,
            "val_accuracy": scores["accuracy"],
            "val_precision_macro": scores["precision_macro"],
            "val_recall_macro": scores["recall_macro"],
            "val_f1_macro": scores["f1_macro"],
            "test_accuracy": multiclass_metrics(test_logits, test_targets)["accuracy"],
            "parameters": count_parameters(current),
            "fit_seconds": duration,
            "inference_ms": latency,
        }
    )
    print(name, "done")

table = pd.DataFrame(rows)
print(table.to_string(index=False))
print("Precision, recall, and F1 use macro averaging.")
print("fit_seconds includes the validation pass inside fit.")
print("inference_ms is the mean forward time of one batch of", BATCH_SIZE, "on", device)

figure, axes = plt.subplots(1, 2, figsize=(9, 3))
for name, history in histories.items():
    axes[0].plot(history.history["train_loss"], marker="o", label=name)
    axes[1].plot(history.history["val_loss"], marker="o", label=name)
axes[0].set_title("training loss")
axes[1].set_title("validation loss")
axes[0].legend()
figure.tight_layout()
plt.show()
"""
            ),
            md("## Exercises\n\n1. Which column is allowed to influence a model change, and which column is only a final report?\n2. Re-run with `EPOCHS = 5` and see whether the ranking of validation F1 changes.\n3. Explain why the inference times are comparable only when the batch size and the device stay fixed."),
        ],
    )

    def bbc_run(filename: str, title: str, vietnamese: str, architecture: str, constructor: str) -> None:
        save(
            f"samples/classification/07_experiments/{filename}",
            opening(
                title,
                vietnamese,
                [
                    "Classify a BBC News article into one topic.",
                    "Use the shared split, vocabulary, and training loop.",
                    "Show the predicted topic name for one article.",
                ],
            )
            + [
                md(
                    """
## Problem definition

Each article has one topic. The model returns one logit per topic. This notebook does not use a pretrained language model.

## Dataset

The CSV is downloaded once with `gdown` and cached under `data/`. Missing text or labels are dropped. The split is stratified by topic with seed 0: 80% train, 10% validation, 10% test.
"""
                ),
                md(
                    """
## Data preprocessing

Tokens are lowercase word and number pieces. The vocabulary is built from the training articles only, with minimum frequency 2, at most 4000 tokens, and sequences truncated to 80 tokens. Padding index 0 and unknown index 1 are reserved. A mask uses 1 for a real token. The same arguments must be used in every BBC experiment so the split and the vocabulary match.
"""
                ),
                code(
                    """
import matplotlib.pyplot as plt

from co3133.data.bbc_news import load_bbc_news

news = load_bbc_news(
    data_dir="data",
    batch_size=32,
    max_length=80,
    min_freq=2,
    max_vocab_size=4000,
    seed=0,
)
print("sizes", news.train_size, news.val_size, news.test_size)
print("text column", news.text_column, "label column", news.label_column)
print("categories", news.index_to_label)
print("distribution", news.distribution)
print("example", news.examples[0]["category"])
print(news.examples[0]["text"][:500])
plt.hist(news.train_lengths, bins=20)
plt.xlabel("training token length")
plt.ylabel("articles")
plt.show()
"""
                ),
                md("## Model architecture\n\n" + architecture),
                md("## Model configuration\n\nOne epoch, Adam at learning rate 0.001, and the data arguments above. Raise `EPOCHS` for a longer run."),
                code(constructor),
                code(
                    """
import time

from co3133.evaluation.metrics import multiclass_metrics
from co3133.training import fit
from co3133.utils.benchmark import count_parameters

def metric_fn(logits, targets):
    scores = multiclass_metrics(logits, targets, average="macro")
    return {"accuracy": scores["accuracy"], "f1_macro": scores["f1"]}

EPOCHS = 1
print("parameters", count_parameters(model))
started = time.perf_counter()
history = fit(
    model=model,
    train_loader=news.train_loader,
    val_loader=news.val_loader,
    criterion=nn.CrossEntropyLoss(),
    optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
    epochs=EPOCHS,
    device=device,
    metric_fn=metric_fn,
)
print("fit seconds", round(time.perf_counter() - started, 2))
print(history.history["train_loss"])
print(history.history["val_metrics"])
"""
                ),
                md("## Evaluation\n\nValidation metrics use macro averaging. The test accuracy is a final report."),
                code(
                    """
from co3133.evaluation.metrics import multiclass_metrics
from co3133.training import predict_loader

val_logits, val_targets = predict_loader(model, news.val_loader, device)
print("validation", multiclass_metrics(val_logits, val_targets, average="macro")["confusion_matrix"])
test_logits, test_targets = predict_loader(model, news.test_loader, device)
print("test accuracy", multiclass_metrics(test_logits, test_targets)["accuracy"])
print("The test split was not used to choose hyperparameters.")
"""
                ),
                md("## Inference\n\nThe predicted class index is mapped back to the topic name."),
                code(
                    """
from co3133.data.text_processing import encode_text, pad_sequences

example = news.examples[0]
ids, _length = encode_text(example["text"], news.vocab, max_length=80)
tokens, mask, lengths = pad_sequences([ids], news.vocab.pad_idx)
model.eval()
with torch.inference_mode():
    logits = model(tokens.to(device), mask=mask.to(device), lengths=lengths.to(device))
predicted = news.index_to_label[int(logits.argmax(dim=-1))]
print("true category:", example["category"])
print("predicted category:", predicted)
print(example["text"][:500])
"""
                ),
                md("## Exercises\n\n1. Explain which tokens the mask removes from the mean or from the last state.\n2. Why would rebuilding the vocabulary on the test articles leak information?\n3. Change `max_length` only in this notebook and say why the comparison notebook would then be unfair."),
            ],
        )

    vocab = "len(news.vocab.itos)"
    classes = "len(news.index_to_label)"
    bbc_run(
        "06_bbc_news_bow_mlp.ipynb",
        "BBC News bag of words",
        "BBC News với túi từ và MLP",
        "Bag-of-words counts tokens and ignores padding, then an MLP classifies the count vector. Aggregation is an identity because the adapter already returns one vector per article.",
        f"""
from co3133.models.adapters import BagOfWords
from co3133.models.classifier import Classifier
from co3133.models.encoders import MLPEncoder

model = Classifier(
    adapter=BagOfWords(vocab_size={vocab}, padding_idx=news.vocab.pad_idx),
    encoder=MLPEncoder(in_features={vocab}, hidden_dim=64),
    aggregation=nn.Identity(),
    head=nn.Linear(64, {classes}),
)
""",
    )
    bbc_run(
        "07_bbc_news_lstm.ipynb",
        "BBC News LSTM",
        "BBC News với LSTM",
        "Token embedding produces a sequence. The LSTM keeps that sequence, and the last valid state is the article vector. Padding does not advance the recurrent state.",
        f"""
from co3133.models.adapters import TokenEmbedding
from co3133.models.aggregation import LastValidState
from co3133.models.classifier import Classifier
from co3133.models.encoders import LSTMEncoder

model = Classifier(
    adapter=TokenEmbedding({vocab}, 64, padding_idx=news.vocab.pad_idx),
    encoder=LSTMEncoder(input_size=64, hidden_size=64),
    aggregation=LastValidState(),
    head=nn.Linear(64, {classes}),
)
""",
    )
    bbc_run(
        "08_bbc_news_gru.ipynb",
        "BBC News GRU",
        "BBC News với GRU",
        "The GRU uses the same embedding and the same last-valid-state summary as the LSTM. Only the recurrent update changes.",
        f"""
from co3133.models.adapters import TokenEmbedding
from co3133.models.aggregation import LastValidState
from co3133.models.classifier import Classifier
from co3133.models.encoders import GRUEncoder

model = Classifier(
    adapter=TokenEmbedding({vocab}, 64, padding_idx=news.vocab.pad_idx),
    encoder=GRUEncoder(input_size=64, hidden_size=64),
    aggregation=LastValidState(),
    head=nn.Linear(64, {classes}),
)
""",
    )
    bbc_run(
        "09_bbc_news_transformer.ipynb",
        "BBC News Transformer",
        "BBC News với Transformer",
        "Token embedding is followed by a Transformer with learned positions. Masked mean pooling ignores padding. No pretrained language model is loaded.",
        f"""
from co3133.models.adapters import TokenEmbedding
from co3133.models.aggregation import MeanPooling
from co3133.models.classifier import Classifier
from co3133.models.encoders import TransformerEncoder

model = Classifier(
    adapter=TokenEmbedding({vocab}, 64, padding_idx=news.vocab.pad_idx),
    encoder=TransformerEncoder(embed_dim=64, num_heads=4, num_layers=2, max_len=80),
    aggregation=MeanPooling(),
    head=nn.Linear(64, {classes}),
)
""",
    )

    save(
        "samples/classification/07_experiments/10_bbc_news_model_comparison.ipynb",
        opening(
            "BBC News model comparison",
            "So sánh mô hình trên BBC News",
            [
                "Train the bag-of-words MLP, LSTM, GRU, and Transformer on one BBC split.",
                "Measure the same metrics, parameter counts, and times for each model.",
                "Print a predicted topic name from each trained model.",
            ],
        )
        + [
            md(
                """
## Problem definition

Every model predicts one BBC topic. The data arguments below are the comparison protocol: seed 0, maximum length 80, vocabulary at most 4000, minimum frequency 2, batch size 32, one epoch, Adam at 0.001.

## Dataset

`load_bbc_news` downloads `bbc-news.csv` if it is not already cached. The loader does not replace BBC News with another dataset.

## Data preprocessing

The vocabulary is fit on the training articles inside that call. Padding masks use 1 for real tokens.

## Model architecture

| Model | Adapter | Encoder | Aggregation | Head |
|---|---|---|---|---|
| Bag of words + MLP | Counts | MLP, hidden 64 | Identity | Linear |
| LSTM | Token embedding, width 64 | LSTM, hidden 64 | Last valid state | Linear |
| GRU | Token embedding, width 64 | GRU, hidden 64 | Last valid state | Linear |
| Transformer | Token embedding, width 64 | Transformer, 2 layers | Masked mean | Linear |

## Model configuration

The table is filled by this run. Precision, recall, and F1 are macro averages on the validation split.
"""
            ),
            code(
                """
import time

import matplotlib.pyplot as plt
import pandas as pd

from co3133.data.bbc_news import load_bbc_news
from co3133.data.text_processing import encode_text, pad_sequences
from co3133.evaluation.metrics import multiclass_metrics
from co3133.models.adapters import BagOfWords, TokenEmbedding
from co3133.models.aggregation import LastValidState, MeanPooling
from co3133.models.classifier import Classifier
from co3133.models.encoders import GRUEncoder, LSTMEncoder, MLPEncoder, TransformerEncoder
from co3133.training import fit, predict_loader
from co3133.utils.benchmark import benchmark_inference_ms, count_parameters

news = load_bbc_news(data_dir="data", batch_size=32, max_length=80, min_freq=2, max_vocab_size=4000, seed=0)
vocab_size = len(news.vocab.itos)
num_classes = len(news.index_to_label)
probe, _labels, probe_mask, probe_lengths = next(iter(news.val_loader))

def metric_fn(logits, targets):
    scores = multiclass_metrics(logits, targets, average="macro")
    return {
        "accuracy": scores["accuracy"],
        "precision_macro": scores["precision"],
        "recall_macro": scores["recall"],
        "f1_macro": scores["f1"],
    }

def factories():
    return {
        "bow_mlp": lambda: Classifier(
            BagOfWords(vocab_size, news.vocab.pad_idx),
            MLPEncoder(vocab_size, 64),
            nn.Identity(),
            nn.Linear(64, num_classes),
        ),
        "lstm": lambda: Classifier(
            TokenEmbedding(vocab_size, 64, news.vocab.pad_idx),
            LSTMEncoder(64, 64),
            LastValidState(),
            nn.Linear(64, num_classes),
        ),
        "gru": lambda: Classifier(
            TokenEmbedding(vocab_size, 64, news.vocab.pad_idx),
            GRUEncoder(64, 64),
            LastValidState(),
            nn.Linear(64, num_classes),
        ),
        "transformer": lambda: Classifier(
            TokenEmbedding(vocab_size, 64, news.vocab.pad_idx),
            TransformerEncoder(64, num_heads=4, num_layers=2, max_len=80),
            MeanPooling(),
            nn.Linear(64, num_classes),
        ),
    }

rows = []
histories = {}
for name, factory in factories().items():
    current = factory()
    started = time.perf_counter()
    history = fit(
        model=current,
        train_loader=news.train_loader,
        val_loader=news.val_loader,
        criterion=nn.CrossEntropyLoss(),
        optimizer=torch.optim.Adam(current.parameters(), lr=1e-3),
        epochs=1,
        device=device,
        metric_fn=metric_fn,
    )
    duration = time.perf_counter() - started
    histories[name] = history
    scores = history.history["val_metrics"][-1]
    latency = benchmark_inference_ms(current, probe, device, mask=probe_mask, lengths=probe_lengths)
    example = news.examples[0]
    ids, _length = encode_text(example["text"], news.vocab, max_length=80)
    tokens, mask, lengths = pad_sequences([ids], news.vocab.pad_idx)
    current.eval()
    with torch.inference_mode():
        logits = current(tokens.to(device), mask=mask.to(device), lengths=lengths.to(device))
    rows.append(
        {
            "model": name,
            "val_accuracy": scores["accuracy"],
            "val_precision_macro": scores["precision_macro"],
            "val_recall_macro": scores["recall_macro"],
            "val_f1_macro": scores["f1_macro"],
            "parameters": count_parameters(current),
            "fit_seconds": duration,
            "inference_ms": latency,
            "example_prediction": news.index_to_label[int(logits.argmax(dim=-1))],
        }
    )
    print(name, "predicted", rows[-1]["example_prediction"], "for", example["category"])

table = pd.DataFrame(rows)
print(table.to_string(index=False))
print("Precision, recall, and F1 use macro averaging on the validation split.")
figure, axis = plt.subplots(figsize=(6, 3))
for name, history in histories.items():
    axis.plot(history.history["val_loss"], marker="o", label=name)
axis.set_xlabel("epoch")
axis.set_ylabel("validation loss")
axis.legend()
figure.tight_layout()
plt.show()
"""
            ),
            md("## Exercises\n\n1. Why does the bag-of-words model ignore word order while the LSTM does not?\n2. Check that every model prints a category name, not only an integer.\n3. Which part of the protocol must stay fixed before a difference in F1 can be attributed to the encoder?"),
        ],
    )


def write_site() -> None:
    lines = [
        "- id: classification",
        "  title: Classification",
        "  open: true",
        "  items:",
    ]
    for index, section in enumerate(SECTIONS):
        lines.append(f"    - id: {section['id']}")
        lines.append(f"      title: {section['title']}")
        lines.append(f"      title_vi: {section['title_vi']}")
        if index == 0:
            lines.append("      checked: true")
        lines.append(f"      lede: \"{section['lede']}\"")
        lines.append("      body: |")
        body = ["## Notebooks", ""]
        for path, title, source in section["notebooks"]:
            body.append(f"- **{title}**")
            body.append(f"  - [View notebook]({BLOB}/{path})")
            body.append(f"  - [Open in Colab]({COLAB}/{path})")
            body.append(f"  - [View Python source]({BLOB}/{source})")
        if section["id"] == "experiments":
            body.extend(
                [
                    "",
                    "Image classification covers the linear model, the MLP, the CNN, and the Transformer.",
                    "Text classification covers the bag-of-words MLP, the LSTM, the GRU, and the Transformer.",
                    "Comparison notebooks measure their tables when you run them. This page does not copy those numbers.",
                ]
            )
        for row in body:
            lines.append(f"        {row}" if row else "")
    lines.extend(
        [
            "- id: samples",
            "  title: Further samples",
            "  open: false",
            "  items:",
            "    - id: detection",
            "      title: Object detection",
            "      title_vi: Phát hiện",
            "      lede: A web tutorial on finding objects in an image and marking each one with a box and a class.",
            "      body: |",
            "        ## Aim",
            "",
            "        Say which objects should be found, and what one prediction contains besides a class label.",
            "",
            "        ## Model",
            "",
            "        Name the detector and the parts that propose boxes and assign classes.",
            "",
            "        ## Training",
            "",
            "        Name the losses for the box and the class, and what a training step changes.",
            "",
            "        ## Check the result",
            "",
            "        Say how a predicted box is matched to a labeled box, and which metric you report.",
            "",
            "        ## Exercises",
            "",
            "        Ask for one change, such as a different set of classes or a different input size.",
            "    - id: segmentation",
            "      title: Segmentation",
            "      title_vi: Phân đoạn",
            "      lede: A web tutorial on labeling every pixel of an image.",
            "      body: |",
            "        ## Aim",
            "",
            "        Say what each pixel should be labeled as, and what the output map looks like.",
            "",
            "        ## Model",
            "",
            "        Name the network and how it keeps the output the same size as the input.",
            "",
            "        ## Training",
            "",
            "        Name the loss on the pixel labels, and what a training step changes.",
            "",
            "        ## Check the result",
            "",
            "        Compare the predicted map with the labeled map, and say which metric you report.",
            "",
            "        ## Exercises",
            "",
            "        Ask for one change, such as a different number of labels or a different encoder.",
            "",
        ]
    )
    SITE.write_text("\n".join(lines), encoding="utf-8")


def write_sample_index() -> None:
    lines = [
        "# Classification tutorials",
        "",
        "Reusable code lives in `src/co3133`. These notebooks explain the pieces and run the experiments.",
        "",
        "Install the package, then open a notebook from the repository root:",
        "",
        "```bash",
        "python -m pip install -e \".[dev]\"",
        "jupyter lab",
        "```",
        "",
        "The same notebooks install the package from GitHub when they are opened in Google Colab.",
        "",
    ]
    for section in SECTIONS:
        lines.append(f"## {section['title']}")
        lines.append("")
        for path, title, source in section["notebooks"]:
            lines.append(f"- [{title}]({path.removeprefix('samples/classification/')}) — `{source}`")
        lines.append("")
    (ROOT / "samples" / "classification" / "README.md").write_text("\n".join(lines), encoding="utf-8")
