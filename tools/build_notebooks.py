"""Write the classification notebooks and the course-site catalog.

Run from the repository root:

    python tools/build_notebooks.py
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT.parent / "co3133" / "_data" / "tutorials.yml"
GITHUB = "https://github.com/ltsach/co3133-code"
COLAB = "https://colab.research.google.com/github/ltsach/co3133-code/blob/main"

SETUP = """
import sys

if "google.colab" in sys.modules:
    import subprocess
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "git+https://github.com/ltsach/co3133-code.git@main",
        ]
    )
""".strip()

IMPORTS = """
import torch
from torch import nn

from co3133.utils.reproducibility import get_device, seed_everything

seed_everything(0)
device = get_device()
print("device:", device)
""".strip()

META = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "pygments_lexer": "ipython3"},
}


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def write_notebook(path: Path, cells: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    book = nbf.v4.new_notebook(cells=cells, metadata=META)
    nbf.write(book, path)


def opening(title: str, vietnamese: str, objectives: list[str]) -> list:
    items = "\n".join(f"- {item}" for item in objectives)
    return [
        md(f"# {title}\n\n*{vietnamese}*\n\n## Learning objectives\n\n{items}"),
        code(SETUP),
        code(IMPORTS),
    ]


def save(relative: str, cells: list) -> None:
    write_notebook(ROOT / relative, cells)


# ---------------------------------------------------------------------------
# Fundamentals
# ---------------------------------------------------------------------------

def fundamentals() -> None:
    base = "samples/classification/01_fundamentals"
    save(
        f"{base}/01_binary_classification.ipynb",
        opening(
            "Binary classification",
            "Phân loại nhị phân",
            [
                "Turn MNIST into the teaching task digit 0 versus every other digit.",
                "Train one logit with BCEWithLogitsLoss.",
                "Turn that logit into a probability and a label with a fixed threshold.",
            ],
        )
        + [
            md(
                """
## Concept

Binary classification assigns each input to one of two classes. This notebook keeps MNIST images and replaces the ten digit labels with a derived label: 1 when the digit is 0, and 0 otherwise.

The model emits one logit. A logit is a real number, not yet a probability and not yet a label.

## Mathematical background

For a logit $z$ and a target $y \\in \\{0,1\\}$,

$$\\hat{y} = \\sigma(z), \\qquad \\ell = -\\big(y \\log \\hat{y} + (1-y) \\log(1-\\hat{y})\\big).$$

`BCEWithLogitsLoss` combines the sigmoid and the loss. The training code does not apply a sigmoid first.

The decision rule uses a threshold that is chosen before looking at the test set. The default here is 0.5.

## Input and output shapes

| Tensor | Shape |
|---|---|
| Image | `(B, 1, 28, 28)` |
| Logit | `(B, 1)` |
| Target | `(B, 1)` float |
| Prediction | `(B, 1)` boolean |
"""
            ),
            code(
                """
from torch.utils.data import DataLoader

from co3133.data.mnist import MappedLabels, as_zero_versus_rest, mnist_datasets

train_set, val_set, test_set = mnist_datasets(data_dir="data", seed=0)
raw_loader = DataLoader(train_set, batch_size=128, shuffle=True)
train_loader = DataLoader(MappedLabels(train_set, as_zero_versus_rest), batch_size=128, shuffle=True)
val_loader = DataLoader(MappedLabels(val_set, as_zero_versus_rest), batch_size=128)
test_loader = DataLoader(MappedLabels(test_set, as_zero_versus_rest), batch_size=128)

import matplotlib.pyplot as plt

images, digits = next(iter(raw_loader))
shown = (images[:8] * 0.3081 + 0.1307).clamp(0, 1)
figure, axes = plt.subplots(1, 8, figsize=(10, 1.6))
for axis, image, digit in zip(axes, shown, digits[:8]):
    axis.imshow(image.squeeze().cpu(), cmap="gray")
    axis.set_title(str(int(digit)))
    axis.axis("off")
figure.tight_layout()
plt.show()
print("image batch:", tuple(images.shape))
"""
            ),
            md("## Implementation\n\nThe positive class is digit 0. `as_zero_versus_rest` builds the float target used by the binary loss."),
            code(
                """
from co3133.models.classifier import Classifier
from co3133.training import fit

model = Classifier(
    adapter=nn.Flatten(start_dim=1),
    encoder=nn.Identity(),
    aggregation=nn.Identity(),
    head=nn.Linear(784, 1),
)
print(model)
"""
            ),
            md("## Demonstration\n\n`DEMO_BATCHES` keeps this first run short. Set it to `None` to use every training batch. The threshold stays at 0.5."),
            code(
                """
from co3133.evaluation.decisions import binary_predictions, sigmoid_probabilities
from co3133.evaluation.metrics import binary_metrics
from co3133.training import predict_loader

DEMO_BATCHES = 20
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
history = fit(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    criterion=criterion,
    optimizer=optimizer,
    epochs=1,
    device=device,
    max_batches=DEMO_BATCHES,
)
print("train loss:", history.history["train_loss"])
print("validation loss:", history.history["val_loss"])

logits, targets = predict_loader(model, val_loader, device, max_batches=5)
print("probabilities:", sigmoid_probabilities(logits[:4]).view(-1).tolist())
print("predictions:", binary_predictions(logits[:4], threshold=0.5).view(-1).tolist())
print(binary_metrics(logits, targets, threshold=0.5))
"""
            ),
            md(
                """
## Exercises

1. Change the positive class from digit 0 to digit 7 and explain which lines change.
2. Print the validation F1 at thresholds 0.3 and 0.7. Which split are you allowed to use while comparing those thresholds?
3. Explain what goes wrong if a sigmoid is applied before `BCEWithLogitsLoss`.
"""
            ),
        ],
    )

    save(
        f"{base}/02_multiclass_classification.ipynb",
        opening(
            "Multi-class classification",
            "Phân loại nhiều lớp, một nhãn",
            [
                "Predict one class out of K with K logits.",
                "Train with CrossEntropyLoss on MNIST and on BBC News.",
                "Read probabilities with softmax and the class with argmax.",
            ],
        )
        + [
            md(
                """
## Concept

Multi-class classification gives each input exactly one label. MNIST has ten digit classes. BBC News has one topic for each article. Both tasks use the same decision rule: the class with the largest logit.

Softmax turns logits into probabilities for inspection. `CrossEntropyLoss` consumes logits, so the training step does not call softmax.

## Mathematical background

For logits $z \\in \\mathbb{R}^K$ and a class index $y$,

$$p_k = \\frac{e^{z_k}}{\\sum_j e^{z_j}}, \\qquad \\hat{y} = \\arg\\max_k z_k.$$

## Input and output shapes

| Task | Input | Logits | Target |
|---|---|---|---|
| MNIST | `(B, 1, 28, 28)` | `(B, 10)` | `(B,)` integer |
| BBC News | `(B, L)` token ids | `(B, K)` | `(B,)` integer |
"""
            ),
            md("## Dataset\n\nThe MNIST validation split is cut from the official training set. The BBC vocabulary is fit on the BBC training articles only."),
            code(
                """
from co3133.data.bbc_news import load_bbc_news
from co3133.data.mnist import mnist_loaders

train_loader, val_loader, test_loader = mnist_loaders(data_dir="data", batch_size=128, seed=0)
images, labels = next(iter(train_loader))
print("MNIST batch:", tuple(images.shape), "label example:", int(labels[0]))

news = load_bbc_news(data_dir="data", batch_size=32, seed=0)
print("BBC sizes:", news.train_size, news.val_size, news.test_size)
print("categories:", news.index_to_label)
print("distribution:", news.distribution)
print("example category:", news.examples[0]["category"])
print(news.examples[0]["text"][:400])
"""
            ),
            md("## Implementation\n\nThe same `Classifier` and the same `fit` function train both models. Only the four components and the loss target change."),
            code(
                """
from co3133.models.adapters import BagOfWords
from co3133.models.classifier import Classifier
from co3133.models.encoders import MLPEncoder

mnist_model = Classifier(
    adapter=nn.Flatten(start_dim=1),
    encoder=nn.Identity(),
    aggregation=nn.Identity(),
    head=nn.Linear(784, 10),
)
news_model = Classifier(
    adapter=BagOfWords(vocab_size=len(news.vocab.itos)),
    encoder=MLPEncoder(in_features=len(news.vocab.itos), hidden_dim=64),
    aggregation=nn.Identity(),
    head=nn.Linear(64, len(news.index_to_label)),
)
print("MNIST logits:", tuple(mnist_model(images[:4]).shape))
tokens, news_labels, mask, lengths = next(iter(news.train_loader))
print("BBC logits:", tuple(news_model(tokens[:4], mask=mask[:4]).shape))
print("BBC targets:", tuple(news_labels.shape))
"""
            ),
            md("## Demonstration\n\nEach call below uses 20 batches so the notebook finishes in a fresh session. The experiment notebooks train on the full splits."),
            code(
                """
from co3133.evaluation.decisions import multiclass_predictions, softmax_probabilities
from co3133.training import fit

criterion = nn.CrossEntropyLoss()
for name, current, current_train, current_val in (
    ("MNIST", mnist_model, train_loader, val_loader),
    ("BBC News", news_model, news.train_loader, news.val_loader),
):
    optimizer = torch.optim.Adam(current.parameters(), lr=1e-3)
    history = fit(
        model=current,
        train_loader=current_train,
        val_loader=current_val,
        criterion=criterion,
        optimizer=optimizer,
        epochs=1,
        device=device,
        max_batches=20,
    )
    print(name, "train loss", round(history.history["train_loss"][-1], 4))

current.eval()
with torch.inference_mode():
    logits = mnist_model(images[:4].to(device))
print("probabilities:", softmax_probabilities(logits)[0].tolist())
print("predicted class:", multiclass_predictions(logits).tolist())
"""
            ),
            md(
                """
## Exercises

1. Why is the MNIST target an integer index, while the binary notebook used a float?
2. Read one BBC prediction with `argmax` and map it through `news.index_to_label`.
3. What would a second label on the same article break in this loss?
"""
            ),
        ],
    )

    save(
        f"{base}/03_multilabel_classification.ipynb",
        opening(
            "Multi-label classification",
            "Phân loại nhiều nhãn",
            [
                "Attach several independent labels to one MNIST digit.",
                "Train one logit per label with BCEWithLogitsLoss.",
                "Threshold each probability on its own.",
            ],
        )
        + [
            md(
                """
## Concept

These labels are created for the lesson. They are not the original MNIST annotation.

For a digit, the three teaching labels are:

1. The digit is even.
2. The digit is greater than 4.
3. The digit is zero.

A digit can carry more than one of these labels. The labels are not mutually exclusive, so softmax and `argmax` are the wrong decision rule.

## Mathematical background

The model returns $K$ logits. Each logit has its own sigmoid and its own binary loss. The decision for label $k$ is $\\sigma(z_k) \\ge t_k$. This notebook uses $t_k = 0.5$ for every label.

## Input and output shapes

| Tensor | Shape |
|---|---|
| Image | `(B, 1, 28, 28)` |
| Logits | `(B, 3)` |
| Targets | `(B, 3)` float |
"""
            ),
            code(
                """
from torch.utils.data import DataLoader

from co3133.data.mnist import MappedLabels, as_teaching_multilabel, mnist_datasets

train_set, val_set, test_set = mnist_datasets(data_dir="data", seed=0)
train_loader = DataLoader(MappedLabels(train_set, as_teaching_multilabel), batch_size=128, shuffle=True)
val_loader = DataLoader(MappedLabels(val_set, as_teaching_multilabel), batch_size=128)
images, targets = next(iter(train_loader))
print("targets:", tuple(targets.shape))
print("columns: is even, is greater than 4, is zero")
print(targets[:4])
"""
            ),
            code(
                """
from co3133.models.classifier import Classifier

model = Classifier(
    adapter=nn.Flatten(start_dim=1),
    encoder=nn.Identity(),
    aggregation=nn.Identity(),
    head=nn.Linear(784, 3),
)
"""
            ),
            code(
                """
from co3133.evaluation.decisions import multilabel_predictions, sigmoid_probabilities
from co3133.training import fit, predict_loader

history = fit(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    criterion=nn.BCEWithLogitsLoss(),
    optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
    epochs=1,
    device=device,
    max_batches=20,
)
logits, heldout = predict_loader(model, val_loader, device, max_batches=2)
print("probabilities:", sigmoid_probabilities(logits[:2]))
print("predictions:", multilabel_predictions(logits[:2], threshold=0.5))
print("targets:", heldout[:2])
"""
            ),
            md(
                """
## Exercises

1. Name a digit whose three teaching labels are all 1, and a digit whose three labels are all 0.
2. Change only the threshold of the "is zero" label. Why can that threshold differ from the others?
3. Explain why one softmax over the three logits would force a decision this task does not want.
"""
            ),
        ],
    )

    save(
        f"{base}/04_logits_and_probabilities.ipynb",
        opening(
            "Logits and probabilities",
            "Logit và xác suất",
            [
                "Keep logits, probabilities, and labels as three different tensors.",
                "Use sigmoid for one logit or for independent labels.",
                "Use softmax only when the classes are mutually exclusive.",
            ],
        )
        + [
            md(
                """
## Concept

A classifier in this course returns logits. A probability is a later transformation. A label is a later decision. Mixing the three makes the loss and the metric describe different objects.

## Mathematical background

$$\\sigma(z) = \\frac{1}{1+e^{-z}}, \\qquad \\mathrm{softmax}(z)_k = \\frac{e^{z_k}}{\\sum_j e^{z_j}}.$$

Sigmoid treats each logit on its own. Softmax makes the K numbers sum to 1.

## Input and output shapes

The tensors below are synthetic. No dataset is required to see the distinction.
"""
            ),
            code(
                """
from co3133.evaluation.decisions import (
    binary_predictions,
    multiclass_predictions,
    multilabel_predictions,
    sigmoid_probabilities,
    softmax_probabilities,
)

binary_logits = torch.tensor([[2.0], [-0.2], [-3.0]])
print("sigmoid:", sigmoid_probabilities(binary_logits).view(-1))
print("threshold 0.5:", binary_predictions(binary_logits).view(-1))

class_logits = torch.tensor([[1.0, 3.0, 0.5], [2.0, 2.1, -1.0]])
print("softmax row sums:", softmax_probabilities(class_logits).sum(dim=-1))
print("argmax:", multiclass_predictions(class_logits))

label_logits = torch.tensor([[2.0, -1.0, 0.0], [-2.0, 1.5, 0.4]])
print("independent decisions:", multilabel_predictions(label_logits, threshold=0.5))
"""
            ),
            md(
                """
## Exercises

1. Find a logit whose sigmoid is above 0.5 and another whose sigmoid is below 0.5.
2. Add a constant to every class logit and show that `argmax` does not change.
3. Show a row where sigmoid would accept two labels and softmax would still return one class.
"""
            ),
        ],
    )

    save(
        f"{base}/05_loss_functions.ipynb",
        opening(
            "Loss functions",
            "Hàm mất mát",
            [
                "Match BCEWithLogitsLoss to binary and multilabel targets.",
                "Match CrossEntropyLoss to integer class indices.",
                "Check the target dtype and shape before the first backward pass.",
            ],
        )
        + [
            md(
                """
## Concept

The loss compares logits with targets. It is not a decision rule. Thresholds and `argmax` stay outside the loss.

## Mathematical background

`BCEWithLogitsLoss` expects float targets in $\\{0,1\\}$ and applies the sigmoid internally. `CrossEntropyLoss` expects an integer class index and applies log-softmax internally.

## Input and output shapes

| Task | Logits | Targets | Loss |
|---|---|---|---|
| Binary | `(B, 1)` | `(B, 1)` float | `BCEWithLogitsLoss` |
| Multi-class | `(B, K)` | `(B,)` long | `CrossEntropyLoss` |
| Multi-label | `(B, K)` | `(B, K)` float | `BCEWithLogitsLoss` |
"""
            ),
            code(
                """
binary_logits = torch.tensor([[1.5], [-0.4]], requires_grad=True)
binary_targets = torch.tensor([[1.0], [0.0]])
binary_loss = nn.BCEWithLogitsLoss()(binary_logits, binary_targets)
binary_loss.backward()
print("binary loss:", float(binary_loss))

class_logits = torch.tensor([[0.2, 1.4, -0.3], [2.0, 0.1, 0.0]], requires_grad=True)
class_targets = torch.tensor([1, 0])
class_loss = nn.CrossEntropyLoss()(class_logits, class_targets)
class_loss.backward()
print("multiclass loss:", float(class_loss))

label_logits = torch.tensor([[1.0, -1.0], [-0.5, 0.7]], requires_grad=True)
label_targets = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
label_loss = nn.BCEWithLogitsLoss()(label_logits, label_targets)
label_loss.backward()
print("multilabel loss:", float(label_loss))
"""
            ),
            md(
                """
## Exercises

1. Pass probabilities into `BCEWithLogitsLoss` and explain the shape or value error you get.
2. Pass one-hot rows to `CrossEntropyLoss` and compare that with passing class indices.
3. Which of the three losses can supervise two positive labels on the same row?
"""
            ),
        ],
    )

    save(
        f"{base}/06_evaluation_metrics.ipynb",
        opening(
            "Evaluation metrics",
            "Độ đo",
            [
                "Compute accuracy, precision, recall, F1, and a confusion matrix from known predictions.",
                "Compare macro, micro, and weighted averages on the same counts.",
                "See why a multilabel confusion count is per label rather than one K-by-K matrix.",
            ],
        )
        + [
            md(
                """
## Concept

The numbers in this notebook come from a hand-built prediction tensor so the arithmetic can be checked by hand. They are not the result of a trained model.

Accuracy counts exact matches. Precision asks how many predicted positives are correct. Recall asks how many actual positives were found. F1 is the harmonic mean of precision and recall.

## Mathematical background

For one class, with true positives $TP$, false positives $FP$, and false negatives $FN$,

$$\\mathrm{precision} = \\frac{TP}{TP+FP}, \\qquad \\mathrm{recall} = \\frac{TP}{TP+FN}, \\qquad F1 = \\frac{2 \\cdot \\mathrm{precision} \\cdot \\mathrm{recall}}{\\mathrm{precision}+\\mathrm{recall}}.$$

Macro averaging gives each class the same weight. Weighted averaging weights each class by its number of true examples. Micro averaging pools the true positives, false positives, and false negatives before computing the scores.

In multi-class classification the confusion matrix has one row per true class and one column per predicted class. In multi-label classification each label has its own positive and negative decision, so the counts are collected per label.

## Input and output shapes

Predictions and targets below have shape `(N,)`. The confusion matrix has shape `(K, K)`.
"""
            ),
            code(
                """
from co3133.evaluation.metrics import confusion_matrix, multilabel_metrics, scores_from_confusion

targets = torch.tensor([0, 0, 0, 1, 1, 2])
predictions = torch.tensor([0, 0, 1, 1, 0, 2])
matrix = confusion_matrix(predictions, targets, num_classes=3)
print(matrix)
for average in ("macro", "micro", "weighted"):
    print(average, scores_from_confusion(matrix, average=average))

label_logits = torch.tensor([[4.0, -4.0], [-4.0, 4.0], [4.0, 4.0], [-4.0, -4.0]])
label_targets = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 0.0]])
print("multilabel macro", multilabel_metrics(label_logits, label_targets, average="macro"))
print("multilabel micro", multilabel_metrics(label_logits, label_targets, average="micro"))
"""
            ),
            md(
                """
## Exercises

1. Recompute precision and recall for class 1 from the printed matrix.
2. Add one more true example of class 2 predicted correctly. Which average moves more, macro or weighted?
3. Explain a case where multi-label accuracy of 0.5 does not mean that half of the examples are completely correct.
"""
            ),
        ],
    )


def architecture() -> None:
    base = "samples/classification/02_model_architecture"
    save(
        f"{base}/01_classification_architecture.ipynb",
        opening(
            "Classification architecture",
            "Kiến trúc mô hình phân loại",
            [
                "Separate a classifier into adapter, encoder, aggregation, and head.",
                "Write the composition $z = H(G(E(A(x))))$.",
                "Read the tensor shape after each component.",
            ],
        )
        + [
            md(
                """
## Concept

Training and the decision rule live outside the model. The model returns logits.

```text
Input
  -> Input Adapter
  -> Feature Encoder
  -> Feature Aggregation
  -> Classification Head
  -> Logits
```

## Mathematical background

$$z = H(G(E(A(x))))$$

- $A$ is the input adapter
- $E$ is the feature encoder
- $G$ is the feature aggregation
- $H$ is the classification head
- $z$ is the logits

## Input and output shapes

The walkthrough uses one synthetic MNIST-shaped batch.
"""
            ),
            code(
                """
from co3133.models.classifier import Classifier
from co3133.models.encoders import MLPEncoder

images = torch.randn(4, 1, 28, 28)
adapter = nn.Flatten(start_dim=1)
encoder = MLPEncoder(in_features=784, hidden_dim=128)
aggregation = nn.Identity()
head = nn.Linear(128, 10)

features = adapter(images)
print("adapter", tuple(features.shape))
features = encoder(features)
print("encoder", tuple(features.shape))
features = aggregation(features)
print("aggregation", tuple(features.shape))
logits = head(features)
print("logits", tuple(logits.shape))

model = Classifier(adapter, encoder, aggregation, head)
print("classifier", tuple(model(images).shape))
"""
            ),
            md(
                """
## Exercises

1. Replace the MLP encoder with `nn.Identity` and write the new logit shape.
2. Where would a sigmoid belong in this diagram, and why is it outside `Classifier`?
3. Which component would have to change first if the input became a sequence of token ids?
"""
            ),
        ],
    )

    linear = """
model = Classifier(
    adapter=nn.Flatten(start_dim=1),
    encoder=nn.Identity(),
    aggregation=nn.Identity(),
    head=nn.Linear(784, 10),
)
""".strip()
    mlp = """
model = Classifier(
    adapter=nn.Flatten(start_dim=1),
    encoder=MLPEncoder(in_features=784, hidden_dim=128),
    aggregation=nn.Identity(),
    head=nn.Linear(128, 10),
)
""".strip()
    save(
        f"{base}/02_linear_classifier.ipynb",
        opening(
            "Linear classifier",
            "Bộ phân loại tuyến tính",
            [
                "Build a linear MNIST classifier as a flattening adapter and a linear head.",
                "Train it with the shared `fit` function.",
                "Leave the encoder and the aggregation as identities.",
            ],
        )
        + [
            md(
                """
## Concept

A linear classifier can still use the four-part interface. Flattening is the adapter. There is no learned encoder and no learned aggregation. The head is `nn.Linear(784, 10)`.

## Mathematical background

$$z = W \\, \\mathrm{vec}(x) + b.$$

## Input and output shapes

`(B, 1, 28, 28)` becomes `(B, 784)` and then `(B, 10)`.
"""
            ),
            code(
                """
from co3133.data.mnist import mnist_loaders
from co3133.models.classifier import Classifier

train_loader, val_loader, test_loader = mnist_loaders(data_dir="data", batch_size=128, seed=0)
"""
                + "\n"
                + linear
            ),
            code(
                """
from co3133.evaluation.metrics import multiclass_metrics
from co3133.training import fit, predict_loader

def metric_fn(logits, targets):
    scores = multiclass_metrics(logits, targets, average="macro")
    return {"accuracy": scores["accuracy"], "f1_macro": scores["f1"]}

history = fit(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    criterion=nn.CrossEntropyLoss(),
    optimizer=torch.optim.Adam(model.parameters(), lr=1e-3),
    epochs=1,
    device=device,
    metric_fn=metric_fn,
    max_batches=30,
)
print(history.history)
logits, targets = predict_loader(model, val_loader, device, max_batches=4)
print("validation accuracy:", multiclass_metrics(logits, targets)["accuracy"])
"""
            ),
            md(
                """
## Exercises

1. Change the head to 1 output and name the loss that replaces `CrossEntropyLoss`.
2. Count the trainable parameters and identify which component owns them.
3. Run the same configuration for a full epoch in the MNIST linear experiment.
"""
            ),
        ],
    )
    save(
        f"{base}/03_composable_classifier.ipynb",
        opening(
            "Composable classifier",
            "Bộ phân loại lắp ghép",
            [
                "Train a linear classifier and an MLP with the same loop.",
                "Change the encoder without rewriting training.",
                "Compare the two short runs on the same MNIST split.",
            ],
        )
        + [
            md(
                """
## Concept

The linear model and the MLP differ in the encoder. Both call `fit` with the same loaders, loss, epoch count, and batch limit.

## Mathematical background

Linear: $z = H(A(x))$.

MLP: $z = H(E(A(x)))$, with $E$ two linear layers and ReLU.

## Input and output shapes

Both models consume `(B, 1, 28, 28)` and return `(B, 10)`.
"""
            ),
            code(
                """
from co3133.data.mnist import mnist_loaders
from co3133.evaluation.metrics import multiclass_metrics
from co3133.models.classifier import Classifier
from co3133.models.encoders import MLPEncoder
from co3133.training import fit, predict_loader
from co3133.utils.benchmark import count_parameters

train_loader, val_loader, test_loader = mnist_loaders(data_dir="data", batch_size=128, seed=0)

def metric_fn(logits, targets):
    return {"accuracy": multiclass_metrics(logits, targets)["accuracy"]}

models = {
    "linear": Classifier(nn.Flatten(start_dim=1), nn.Identity(), nn.Identity(), nn.Linear(784, 10)),
    "mlp": Classifier(nn.Flatten(start_dim=1), MLPEncoder(784, 128), nn.Identity(), nn.Linear(128, 10)),
}
for name, current in models.items():
    history = fit(
        model=current,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=nn.CrossEntropyLoss(),
        optimizer=torch.optim.Adam(current.parameters(), lr=1e-3),
        epochs=1,
        device=device,
        metric_fn=metric_fn,
        max_batches=30,
    )
    logits, targets = predict_loader(current, val_loader, device, max_batches=4)
    print(name, "parameters", count_parameters(current), "accuracy", multiclass_metrics(logits, targets)["accuracy"])
"""
            ),
            md(
                """
## Exercises

1. Which lines are different between the two constructors?
2. Why is a 30-batch accuracy not yet a claim about the full test set?
3. Add a third constructor that uses `LinearEncoder` and train it with the same `fit` call.
"""
            ),
        ],
    )


def adapters() -> None:
    base = "samples/classification/03_input_adapters"
    save(
        f"{base}/01_vector_adapter.ipynb",
        opening(
            "Vector adapter",
            "Adapter cho vector",
            [
                "Pass a vector through unchanged.",
                "Project a vector to a chosen width.",
                "Place either adapter in front of a classifier.",
            ],
        )
        + [
            md(
                """
## Concept

A vector adapter does not classify. It prepares a feature vector for the encoder.

## Mathematical background

Identity: $A(x) = x$.

Linear projection: $A(x) = Wx + b$.

## Input and output shapes

| Adapter | Input | Output |
|---|---|---|
| Identity | `(B, D)` | `(B, D)` |
| Linear projection | `(B, D_in)` | `(B, D)` |
"""
            ),
            code(
                """
from co3133.models.adapters import IdentityAdapter, LinearProjection
from co3133.models.classifier import Classifier

features = torch.randn(8, 12)
print("identity", tuple(IdentityAdapter()(features).shape))
print("projection", tuple(LinearProjection(12, 5)(features).shape))
model = Classifier(LinearProjection(12, 5), nn.Identity(), nn.Identity(), nn.Linear(5, 2))
print("logits", tuple(model(features).shape))
"""
            ),
            md(
                """
## Exercises

1. What fails if the linear head expects 5 features but the projection outputs 4?
2. When is the identity adapter preferable to a projection?
3. Build a projection whose output matches an `MLPEncoder` with `in_features=32`.
"""
            ),
        ],
    )
    save(
        f"{base}/02_image_adapter.ipynb",
        opening(
            "Image adapter",
            "Adapter cho ảnh",
            [
                "Keep an image in `(B, C, H, W)` for a convolutional encoder.",
                "Flatten an image for a linear encoder.",
                "Check both paths on an MNIST batch.",
            ],
        )
        + [
            md(
                """
## Concept

The image identity adapter is the right front door for a CNN. Flatten is the right front door for a linear model or an MLP. The pixels are the same; the layout changes.

## Mathematical background

$$\\mathrm{vec}(x) \\in \\mathbb{R}^{CHW}.$$

For MNIST, $C=1$, $H=W=28$, so the vector length is 784.

## Input and output shapes

| Adapter | Input | Output |
|---|---|---|
| Image identity | `(B, C, H, W)` | `(B, C, H, W)` |
| Flatten | `(B, C, H, W)` | `(B, CHW)` |
"""
            ),
            code(
                """
import matplotlib.pyplot as plt

from co3133.data.mnist import mnist_loaders
from co3133.models.adapters import FlattenAdapter, IdentityAdapter

train_loader, val_loader, test_loader = mnist_loaders(data_dir="data", batch_size=32, seed=0)
images, labels = next(iter(train_loader))
print("identity", tuple(IdentityAdapter()(images).shape))
print("flatten", tuple(FlattenAdapter()(images).shape))
shown = (images[0] * 0.3081 + 0.1307).clamp(0, 1)
plt.imshow(shown.squeeze().cpu(), cmap="gray")
plt.title("digit " + str(int(labels[0])))
plt.axis("off")
plt.show()
"""
            ),
            md(
                """
## Exercises

1. Which later component can accept the identity output, a linear layer or a convolution?
2. Compute `1 * 28 * 28` from the flattened shape rather than from memory.
3. Explain why this adapter does not normalize the image. Where does normalization happen?
"""
            ),
        ],
    )
    save(
        f"{base}/03_patch_embedding.ipynb",
        opening(
            "Patch embedding",
            "Nhúng patch",
            [
                "Cut an MNIST image into non-overlapping 7 by 7 patches.",
                "Check that the image size is divisible by the patch size.",
                "Produce a sequence the transformer encoder can read.",
            ],
        )
        + [
            md(
                """
## Concept

Patch embedding turns an image into a sequence. Each patch is projected to a vector of width $D$. Positional information is added later, in the transformer encoder, so it is not added twice.

## Mathematical background

$$L = \\frac{H}{P} \\times \\frac{W}{P}.$$

MNIST uses $H = W = 28$ and $P = 7$, so $L = 4 \\times 4 = 16$.

## Input and output shapes

Input `(B, 1, 28, 28)`. Output `(B, 16, D)`.
"""
            ),
            code(
                """
import matplotlib.pyplot as plt

from co3133.data.mnist import mnist_loaders
from co3133.models.adapters import PatchEmbedding

train_loader, val_loader, test_loader = mnist_loaders(data_dir="data", batch_size=16, seed=0)
images, labels = next(iter(train_loader))
embedding = PatchEmbedding(image_size=28, patch_size=7, in_channels=1, embed_dim=64)
sequence = embedding(images)
print("sequence", tuple(sequence.shape))

picture = (images[0, 0] * 0.3081 + 0.1307).clamp(0, 1).cpu()
figure, axes = plt.subplots(4, 4, figsize=(4, 4))
for row in range(4):
    for col in range(4):
        crop = picture[row * 7:(row + 1) * 7, col * 7:(col + 1) * 7]
        axes[row, col].imshow(crop, cmap="gray")
        axes[row, col].axis("off")
figure.suptitle("digit " + str(int(labels[0])))
figure.tight_layout()
plt.show()
"""
            ),
            code(
                """
try:
    PatchEmbedding(image_size=28, patch_size=6)
except ValueError as exc:
    print(exc)
"""
            ),
            md(
                """
## Exercises

1. Which patch size other than 7 also divides 28? How many patches does it produce?
2. Why does the constructor reject patch size 6 before any forward pass?
3. Draw the path from this sequence to a 10-logit head. Which aggregation removes $L$?
"""
            ),
        ],
    )
    save(
        f"{base}/04_token_embedding.ipynb",
        opening(
            "Token embedding",
            "Nhúng token",
            [
                "Follow one BBC article from text to a feature sequence.",
                "See token ids, padding, and the embedding lookup.",
                "Keep the padding row available for the encoder mask.",
            ],
        )
        + [
            md(
                """
## Concept

```text
Text -> Tokens -> Token IDs -> Embedding -> Feature sequence
```

The vocabulary is built from the training articles. Unknown tokens use index 1. Padding uses index 0, and its embedding row is not trained.

## Mathematical background

A token id $i$ selects row $i$ of a matrix $E \\in \\mathbb{R}^{V \\times D}$.

## Input and output shapes

| Step | Shape |
|---|---|
| Token ids | `(B, L)` |
| Mask | `(B, L)` with 1 for real tokens |
| Embedding | `(B, L, D)` |
"""
            ),
            code(
                """
from co3133.data.bbc_news import load_bbc_news
from co3133.data.text_processing import encode_text, pad_sequences
from co3133.models.adapters import TokenEmbedding

news = load_bbc_news(data_dir="data", batch_size=8, seed=0, max_length=40)
print("vocabulary", len(news.vocab.itos), "categories", news.index_to_label)
tokens, labels, mask, lengths = next(iter(news.train_loader))
print("ids", tuple(tokens.shape))
print("mask", tuple(mask.shape), "lengths", lengths[:4].tolist())
embedded = TokenEmbedding(len(news.vocab.itos), 32, padding_idx=news.vocab.pad_idx)(tokens)
print("embedding", tuple(embedded.shape))

ids, length = encode_text(news.examples[0]["text"], news.vocab, max_length=40)
row, row_mask, row_length = pad_sequences([ids], news.vocab.pad_idx)
print("example category:", news.examples[0]["category"])
print("example ids:", row[0, :12].tolist(), "length", int(row_length))
"""
            ),
            md(
                """
## Exercises

1. Which index is padding, and which index is the unknown token?
2. Why must the vocabulary ignore validation and test articles?
3. What happens to the embedding of a token that was rare in training and fell below `min_freq`?
"""
            ),
        ],
    )
    save(
        f"{base}/05_time_series_projection.ipynb",
        opening(
            "Time-series projection",
            "Phép chiếu chuỗi thời gian",
            [
                "Project each time step independently.",
                "Change the feature width while keeping the time axis.",
                "Connect the result to a recurrent encoder.",
            ],
        )
        + [
            md(
                """
## Concept

A synthetic series stands in for a sensor window. The projection is a linear map on the last dimension.

## Mathematical background

For a step $x_t \\in \\mathbb{R}^{F}$,

$$h_t = W x_t + b \\in \\mathbb{R}^{D}.$$

## Input and output shapes

`(B, T, F)` becomes `(B, T, D)`.
"""
            ),
            code(
                """
from co3133.models.adapters import TimeSeriesProjection
from co3133.models.classifier import Classifier
from co3133.models.encoders import GRUEncoder
from co3133.models.aggregation import LastValidState

series = torch.randn(4, 12, 3)
projected = TimeSeriesProjection(in_features=3, embed_dim=8)(series)
print("projected", tuple(projected.shape))
model = Classifier(
    adapter=TimeSeriesProjection(3, 8),
    encoder=GRUEncoder(input_size=8, hidden_size=8),
    aggregation=LastValidState(),
    head=nn.Linear(8, 2),
)
print("logits", tuple(model(series).shape))
"""
            ),
            md(
                """
## Exercises

1. Which axis is time, and which axis is the feature being projected?
2. Why is this map not yet a recurrent encoder?
3. Change `embed_dim` and name the encoder argument that must follow it.
"""
            ),
        ],
    )


def encoders() -> None:
    base = "samples/classification/04_feature_encoders"
    save(
        f"{base}/01_linear_encoder.ipynb",
        opening(
            "Linear encoder",
            "Encoder tuyến tính",
            [
                "Apply a linear map and ReLU to a flattened image.",
                "Read the change from D_in to D_out.",
                "Hand the result to a classification head.",
            ],
        )
        + [
            md(
                """
## Concept

A linear encoder is an affine map followed by ReLU. It is not the classification head: its output is still a feature vector.

## Mathematical background

$$h = \\mathrm{ReLU}(Wx + b).$$

## Input and output shapes

`(B, D_in)` becomes `(B, D_out)`.
"""
            ),
            code(
                """
from co3133.models.classifier import Classifier
from co3133.models.encoders import LinearEncoder

images = torch.randn(4, 1, 28, 28)
flat = nn.Flatten(start_dim=1)(images)
encoded = LinearEncoder(784, 32)(flat)
print("encoded", tuple(encoded.shape))
model = Classifier(nn.Flatten(start_dim=1), LinearEncoder(784, 32), nn.Identity(), nn.Linear(32, 10))
print("logits", tuple(model(images).shape))
"""
            ),
            md("## Exercises\n\n1. Remove the ReLU in a one-line alternative and say what property of the feature changes.\n2. Why is a second linear head still required after this encoder?\n3. Match `out_features` of the encoder with `in_features` of the head."),
        ],
    )
    save(
        f"{base}/02_mlp_encoder.ipynb",
        opening(
            "MLP encoder",
            "Encoder MLP",
            [
                "Stack two linear layers and ReLU.",
                "Use a flattened MNIST batch as the illustration.",
                "Keep the classification head separate.",
            ],
        )
        + [
            md(
                """
## Concept

`MLPEncoder` maps `(B, D_in)` to `(B, D_out)`. By default `D_out` equals `hidden_dim`.

## Mathematical background

$$h = \\mathrm{ReLU}(W_2 \\, \\mathrm{ReLU}(W_1 x + b_1) + b_2).$$

## Input and output shapes

A flattened MNIST image enters as `(B, 784)` and leaves as `(B, 128)`.
"""
            ),
            code(
                """
from co3133.data.mnist import mnist_loaders
from co3133.models.encoders import MLPEncoder

train_loader, val_loader, test_loader = mnist_loaders(data_dir="data", batch_size=32, seed=0)
images, labels = next(iter(train_loader))
encoded = MLPEncoder(in_features=784, hidden_dim=128)(images.flatten(start_dim=1))
print("labels", labels[:8].tolist())
print("encoded", tuple(encoded.shape))
"""
            ),
            md("## Exercises\n\n1. Set `out_features=64` and write the new shape.\n2. Compare this encoder with `LinearEncoder` using the same output width.\n3. Which component in the four-part model should stay `nn.Identity` for this vector?"),
        ],
    )
    save(
        f"{base}/03_cnn_encoder.ipynb",
        opening(
            "CNN encoder",
            "Encoder tích chập",
            [
                "Keep the image layout through two convolution blocks.",
                "Read the spatial size after each pooling step.",
                "Inspect a few feature maps.",
            ],
        )
        + [
            md(
                """
## Concept

`CNNEncoder` uses a 3 by 3 convolution, ReLU, and 2 by 2 max pooling, then repeats that block. The adapter in front of it is an identity because the convolution expects `(B, C, H, W)`.

## Mathematical background

Each pooling with stride 2 halves the height and the width. MNIST goes from 28 to 14 to 7.

## Input and output shapes

Input `(B, 1, 28, 28)`. Output `(B, C_out, 7, 7)`.
"""
            ),
            code(
                """
import matplotlib.pyplot as plt

from co3133.data.mnist import mnist_loaders
from co3133.models.encoders import CNNEncoder

train_loader, val_loader, test_loader = mnist_loaders(data_dir="data", batch_size=16, seed=0)
images, labels = next(iter(train_loader))
encoder = CNNEncoder(in_channels=1, out_channels=32)
maps = encoder(images)
print("feature maps", tuple(maps.shape))
figure, axes = plt.subplots(1, 8, figsize=(10, 1.6))
for axis, channel in zip(axes, maps[0]):
    axis.imshow(channel.detach().cpu(), cmap="magma")
    axis.axis("off")
figure.suptitle("digit " + str(int(labels[0])))
figure.tight_layout()
plt.show()
"""
            ),
            md("## Exercises\n\n1. Predict the spatial size if a third pooling layer were added.\n2. Which aggregation turns `(B, 32, 7, 7)` into `(B, 32)`?\n3. Why is the channel count of the last convolution the input width of the linear head?"),
        ],
    )

    def sequence_notebook(filename: str, title: str, vietnamese: str, class_name: str, note: str) -> None:
        save(
            f"{base}/{filename}",
            opening(
                title,
                vietnamese,
                [
                    "Read a batch of BBC token embeddings.",
                    "Keep the sequence axis in the encoder output.",
                    "Use lengths so padding does not update the recurrent state.",
                ],
            )
            + [
                md(
                    f"""
## Concept

{note}

The convention in this course is batch-first: `(B, L, D)`.

## Mathematical background

At a valid step the network updates a hidden state. `pack_padded_sequence` stops that update after the true length of each article. The encoder still returns a padded tensor of the original length so later aggregation can use the mask.

## Input and output shapes

Input `(B, L, D)`. Output `(B, L, H)`.
"""
                ),
                code(
                    f"""
from co3133.data.bbc_news import load_bbc_news
from co3133.models.adapters import TokenEmbedding
from co3133.models.encoders import {class_name}

news = load_bbc_news(data_dir="data", batch_size=16, seed=0, max_length=40)
tokens, labels, mask, lengths = next(iter(news.train_loader))
embedded = TokenEmbedding(len(news.vocab.itos), 32, padding_idx=0)(tokens)
encoded = {class_name}(input_size=32, hidden_size=16)(embedded, mask=mask, lengths=lengths)
print("categories", news.index_to_label)
print("embedded", tuple(embedded.shape))
print("encoded", tuple(encoded.shape))
print("lengths", lengths[:4].tolist())
"""
                ),
                md("## Exercises\n\n1. What does the second dimension represent after the encoder?\n2. Why is the hidden state at a padding position not a reliable summary?\n3. Which aggregation reads the last valid position rather than the last column?"),
            ],
        )

    sequence_notebook(
        "04_rnn_encoder.ipynb",
        "RNN encoder",
        "Encoder RNN",
        "RNNEncoder",
        "A simple recurrent encoder carries one hidden vector from token to token.",
    )
    sequence_notebook(
        "05_lstm_encoder.ipynb",
        "LSTM encoder",
        "Encoder LSTM",
        "LSTMEncoder",
        "An LSTM keeps a hidden state and a cell state. This encoder returns the hidden state at every position.",
    )
    sequence_notebook(
        "06_gru_encoder.ipynb",
        "GRU encoder",
        "Encoder GRU",
        "GRUEncoder",
        "A GRU updates one hidden state with reset and update gates. The output layout matches the LSTM encoder.",
    )
    save(
        f"{base}/07_transformer_encoder.ipynb",
        opening(
            "Transformer encoder",
            "Encoder Transformer",
            [
                "Add learned positions to a sequence.",
                "Run the same encoder on MNIST patches and on BBC token embeddings.",
                "Hide padding from self-attention with a key padding mask.",
            ],
        )
        + [
            md(
                """
## Concept

Image patches and text tokens are both sequences, but they are not the same kind of sequence. A patch is a piece of a fixed grid. A token is a word piece whose neighbors may be padding. Both enter the encoder as `(B, L, D)`.

The encoder adds a learned positional vector. Set `prepend_cls=True` only when a CLS vector should be inserted before the encoder layers. The mask then gains a leading 1 for that CLS position.

## Mathematical background

Self-attention builds a weighted sum of values. A key padding mask stops padded positions from contributing. The course mask uses 1 for a real position; PyTorch's `src_key_padding_mask` uses True for padding, and the encoder flips the mask.

## Input and output shapes

Input `(B, L, D)`. Output `(B, L, D)` unless a CLS token is prepended, in which case the length is `L + 1`.
"""
            ),
            code(
                """
from co3133.data.bbc_news import load_bbc_news
from co3133.data.mnist import mnist_loaders
from co3133.models.adapters import PatchEmbedding, TokenEmbedding
from co3133.models.encoders import TransformerEncoder

train_loader, val_loader, test_loader = mnist_loaders(data_dir="data", batch_size=8, seed=0)
images, digits = next(iter(train_loader))
patches = PatchEmbedding(28, 7, 1, 32)(images)
vision = TransformerEncoder(embed_dim=32, num_heads=4, num_layers=1, max_len=32)
print("patches", tuple(patches.shape), "encoded", tuple(vision(patches).shape))

news = load_bbc_news(data_dir="data", batch_size=8, seed=0, max_length=24)
tokens, labels, mask, lengths = next(iter(news.train_loader))
embedded = TokenEmbedding(len(news.vocab.itos), 32)(tokens)
text = TransformerEncoder(embed_dim=32, num_heads=4, num_layers=1, max_len=32)
print("tokens", tuple(embedded.shape), "encoded", tuple(text(embedded, mask=mask).shape))
print("A patch sequence has no padding. A token sequence does, so only the text call receives mask.")
"""
            ),
            md("## Exercises\n\n1. Why can the image call omit `mask` while the text call should not?\n2. What extra length appears when `prepend_cls=True`?\n3. Which component must consume that CLS position if it is the summary of the sequence?"),
        ],
    )
    save(
        f"{base}/08_mamba_encoder.ipynb",
        opening(
            "Mamba encoder",
            "Encoder Mamba",
            [
                "Treat Mamba as an optional sequence encoder.",
                "See a clear message when mamba-ssm is not installed.",
                "Leave the rest of the course runnable without it.",
            ],
        )
        + [
            md(
                """
## Concept

Mamba is a selective state-space sequence model. It is an advanced option in this course, not part of the core path. The other notebooks do not import it.

## Mathematical background

A state-space layer maps an input sequence to an output sequence of the same length. The optional package `mamba-ssm` supplies the CUDA kernel used here. A normal class environment does not need that package.

## Input and output shapes

When the package and the hardware are available, input `(B, L, D)` returns `(B, L, D)`.
"""
            ),
            code(
                """
from co3133.models.encoders import MambaEncoder

try:
    encoder = MambaEncoder(embed_dim=16)
    sequence = torch.randn(2, 8, 16)
    print("encoded", tuple(encoder(sequence).shape))
except ImportError as exc:
    print(exc)
    print("Mamba is unavailable in this environment. Continue with the LSTM, GRU, or Transformer notebooks.")
"""
            ),
            md("## Exercises\n\n1. Which import fails when the optional package is missing?\n2. Why is that failure kept out of `Classifier` and out of the core notebooks?\n3. If the encoder became available, which aggregation from the sequence notebooks could summarize it?"),
        ],
    )


def aggregation() -> None:
    base = "samples/classification/05_feature_aggregation"
    save(
        f"{base}/01_identity.ipynb",
        opening("Identity aggregation", "Giữ nguyên đặc trưng", ["Leave a vector unchanged before the head.", "Use this after an encoder that already returns `(B, D)`."])
        + [
            md("## Concept\n\nIdentity aggregation is the right choice after a linear encoder, an MLP, or a bag-of-words vector.\n\n## Mathematical background\n\n$$G(h) = h.$$\n\n## Input and output shapes\n\n`(B, D)` stays `(B, D)`."),
            code(
                """
from co3133.models.aggregation import IdentityAggregation

features = torch.randn(4, 16)
print(tuple(IdentityAggregation()(features).shape))
"""
            ),
            md("## Exercises\n\n1. Why is identity the wrong aggregation after a CNN feature map?\n2. Which head width matches this output?\n3. Replace identity with flatten on a rank-2 tensor and compare the shape."),
        ],
    )
    save(
        f"{base}/02_flatten.ipynb",
        opening("Flatten aggregation", "Làm phẳng đặc trưng", ["Turn a feature map into a vector.", "See the product of the remaining dimensions."])
        + [
            md("## Concept\n\nFlatten aggregation is available when a later linear head must see every spatial location. Global average pooling is the alternative that keeps only one value per channel.\n\n## Mathematical background\n\n$$G(h) = \\mathrm{vec}(h) \\in \\mathbb{R}^{C \\cdot H \\cdot W}.$$\n\n## Input and output shapes\n\n`(B, C, H, W)` becomes `(B, C*H*W)`."),
            code(
                """
from co3133.models.aggregation import FlattenAggregation

maps = torch.randn(4, 8, 7, 7)
print(tuple(FlattenAggregation()(maps).shape))
"""
            ),
            md("## Exercises\n\n1. Compute `8 * 7 * 7` and match it to the printed shape.\n2. How does the parameter count of the next linear layer change if the map grows from 7 to 14?\n3. When would pooling be a better summary than keeping every location?"),
        ],
    )
    save(
        f"{base}/03_global_average_pooling.ipynb",
        opening("Global average pooling", "Gộp trung bình toàn cục", ["Average each channel over height and width.", "Connect a CNN encoder to a linear head."])
        + [
            md("## Concept\n\nGlobal average pooling removes the spatial grid and keeps the channel count.\n\n## Mathematical background\n\n$$G(h)_c = \\frac{1}{HW}\\sum_{u,v} h_{cuv}.$$\n\n## Input and output shapes\n\n`(B, C, H, W)` becomes `(B, C)`."),
            code(
                """
from co3133.models.aggregation import GlobalAveragePooling
from co3133.models.classifier import Classifier
from co3133.models.encoders import CNNEncoder

images = torch.randn(2, 1, 28, 28)
maps = CNNEncoder(1, 16)(images)
print("maps", tuple(maps.shape), "pooled", tuple(GlobalAveragePooling()(maps).shape))
model = Classifier(nn.Identity(), CNNEncoder(1, 16), GlobalAveragePooling(), nn.Linear(16, 10))
print("logits", tuple(model(images).shape))
"""
            ),
            md("## Exercises\n\n1. Which dimension survives the average?\n2. Why is the linear head width 16 in the example above?\n3. Compare the output rank with flatten aggregation on the same map."),
        ],
    )
    save(
        f"{base}/04_mean_max_pooling.ipynb",
        opening("Mean and max pooling", "Gộp trung bình và cực đại", ["Summarize a sequence by a masked mean.", "Summarize a sequence by a masked max.", "Ignore padding in both reductions."])
        + [
            md("## Concept\n\nSequence pooling must skip padding. The mask uses 1 for a real token and 0 for padding.\n\n## Mathematical background\n\nThe masked mean divides by the count of real positions, not by the padded length. The masked max fills padding with a very small number before the maximum.\n\n## Input and output shapes\n\n| Method | Input | Output |\n|---|---|---|\n| Mean | `(B, L, D)` | `(B, D)` |\n| Max | `(B, L, D)` | `(B, D)` |"),
            code(
                """
from co3133.models.aggregation import MaxPooling, MeanPooling

features = torch.tensor([[[1.0, 0.0], [3.0, 0.0], [99.0, 99.0]], [[2.0, 2.0], [4.0, 0.0], [6.0, 0.0]]])
mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
print("mean", MeanPooling()(features, mask=mask))
print("max", MaxPooling()(features, mask=mask))
"""
            ),
            md("## Exercises\n\n1. Why is 99 absent from the first mean?\n2. What would the first mean become if the mask were ignored?\n3. Which reduction is more sensitive to one large feature?"),
        ],
    )
    save(
        f"{base}/05_last_valid_state.ipynb",
        opening("Last valid state", "Trạng thái hợp lệ cuối", ["Read the hidden state at the last real token.", "Use lengths from the mask.", "Pair this summary with an LSTM or GRU."])
        + [
            md("## Concept\n\nThe last column of a padded batch is often padding. The last valid state is the hidden state at position `length - 1`.\n\n## Mathematical background\n\n$$G(h)_i = h_{i,\\, n_i - 1}.$$\n\n## Input and output shapes\n\n`(B, L, D)` becomes `(B, D)`."),
            code(
                """
from co3133.models.aggregation import LastValidState

features = torch.tensor([[[1.0], [3.0], [99.0]], [[2.0], [4.0], [6.0]]])
mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
print(LastValidState()(features, mask=mask).view(-1).tolist())
"""
            ),
            md("## Exercises\n\n1. Which value is selected for the first row, and why is it not 99?\n2. How is the index obtained from the mask?\n3. Why does this match an LSTM better than selecting column `-1` of a padded batch?"),
        ],
    )
    save(
        f"{base}/06_cls_token.ipynb",
        opening("CLS token", "Token CLS", ["Add the CLS vector before the encoder layers.", "Read position 0 after the encoder.", "Avoid treating CLS as a pooling operation that invents its own token."])
        + [
            md(
                """
## Concept

The CLS token has to be added before the encoder, not after it. `TransformerEncoder(prepend_cls=True)` inserts a learned vector at index 0 and extends the mask with a leading 1. `CLSTokenSelection` then reads index 0.

## Mathematical background

If the token sequence is $x_1,\\ldots,x_L$, the encoder receives $c, x_1,\\ldots,x_L$. The summary is the encoder output at position 0.

## Input and output shapes

The encoder output is `(B, L+1, D)`. CLS selection returns `(B, D)`.
"""
            ),
            code(
                """
from co3133.models.aggregation import CLSTokenSelection
from co3133.models.encoders import TransformerEncoder

sequence = torch.randn(2, 5, 16)
mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])
encoded = TransformerEncoder(16, num_heads=4, num_layers=1, max_len=8, prepend_cls=True)(sequence, mask=mask)
print("with CLS", tuple(encoded.shape))
print("summary", tuple(CLSTokenSelection()(encoded).shape))
"""
            ),
            md("## Exercises\n\n1. Why is the length 6 rather than 5?\n2. What would index 0 contain if `prepend_cls` stayed false?\n3. Which mask value is written for the new first position?"),
        ],
    )
    save(
        f"{base}/07_attention_pooling.ipynb",
        opening("Attention pooling", "Gộp bằng attention", ["Score each position with a linear layer.", "Mask padding before the softmax.", "Return a weighted sum of the sequence."])
        + [
            md(
                """
## Concept

Attention pooling learns which positions matter. It is still a summary into one vector, so the head remains a linear layer on `(B, D)`.

## Mathematical background

$$\\alpha = \\mathrm{softmax}(w^\\top h_t), \\qquad G(h) = \\sum_t \\alpha_t h_t.$$

Padding scores are set to a very small number before the softmax.

## Input and output shapes

`(B, L, D)` becomes `(B, D)`.
"""
            ),
            code(
                """
from co3133.models.aggregation import AttentionPooling

features = torch.randn(4, 6, 8)
mask = torch.tensor([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0], [1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]])
summary = AttentionPooling(embed_dim=8)(features, mask=mask)
print(tuple(summary.shape))
"""
            ),
            md("## Exercises\n\n1. What happens to a padding position in the softmax?\n2. How is this different from a uniform masked mean?\n3. Which earlier tensor must have width 8 for this constructor?"),
        ],
    )


def heads() -> None:
    base = "samples/classification/06_classification_heads"
    save(
        f"{base}/01_linear_head.ipynb",
        opening("Linear head", "Đầu ra tuyến tính", ["Map a feature vector to logits.", "Keep probabilities and labels out of the head."])
        + [
            md("## Concept\n\n`LinearHead` is an `nn.Linear` layer with an explicit name. Its output is logits for every task in this course.\n\n## Mathematical background\n\n$$z = W h + b.$$\n\n## Input and output shapes\n\n`(B, D)` becomes `(B, K)`, or `(B, 1)` for a binary logit."),
            code(
                """
from co3133.models.heads import LinearHead

features = torch.randn(5, 8)
print("binary", tuple(LinearHead(8, 1)(features).shape))
print("multiclass", tuple(LinearHead(8, 10)(features).shape))
print("multilabel", tuple(LinearHead(8, 3)(features).shape))
"""
            ),
            md("## Exercises\n\n1. Which output width is a binary head?\n2. Why is a softmax inside the head harmful for `CrossEntropyLoss`?\n3. Name the tensor that should be stored if a checkpoint is used for a later decision."),
        ],
    )

    def head_task(filename, title, vietnamese, loss_code, build, decision) -> None:
        save(
            f"{base}/{filename}",
            opening(
                title,
                vietnamese,
                [
                    "Match the head width to the task.",
                    "Call the matching loss on logits.",
                    "Apply the decision rule only after the loss.",
                ],
            )
            + [
                md(
                    """
## Concept

The head returns logits. The table for this course is:

| Task | Output | Loss | Decision |
|---|---|---|---|
| Binary | `(B, 1)` | `BCEWithLogitsLoss` | threshold |
| Multi-class | `(B, K)` | `CrossEntropyLoss` | argmax |
| Multi-label | `(B, K)` | `BCEWithLogitsLoss` | independent thresholds |

Binary and multilabel targets are floats. Multiclass targets are integer class indices.

## Mathematical background

No sigmoid is applied before `BCEWithLogitsLoss`. No softmax is applied before `CrossEntropyLoss`.

## Input and output shapes

The demonstration uses synthetic features so the head, the loss, and the decision can be read without a dataset download.
"""
                ),
                code(build + "\n" + loss_code + "\n" + decision),
                md("## Exercises\n\n1. Print logits, probabilities, and labels as three separate tensors.\n2. Which of those three tensors enters the loss?\n3. Change the threshold or the class count and name the line that owns that choice."),
            ],
        )

    head_task(
        "02_binary_classification.ipynb",
        "Binary head",
        "Đầu ra nhị phân",
        """
logits = LinearHead(6, 1)(torch.randn(7, 6))
targets = torch.randint(0, 2, (7, 1)).float()
print("loss", float(nn.BCEWithLogitsLoss()(logits, targets)))
""",
        "from co3133.evaluation.decisions import binary_predictions, sigmoid_probabilities\nfrom co3133.models.heads import LinearHead",
        """
print("probabilities", sigmoid_probabilities(logits[:3]).view(-1))
print("labels", binary_predictions(logits[:3], threshold=0.5).view(-1))
""",
    )
    head_task(
        "03_multiclass_classification.ipynb",
        "Multi-class head",
        "Đầu ra nhiều lớp",
        """
logits = LinearHead(6, 4)(torch.randn(7, 6))
targets = torch.randint(0, 4, (7,))
print("loss", float(nn.CrossEntropyLoss()(logits, targets)))
""",
        "from co3133.evaluation.decisions import multiclass_predictions, softmax_probabilities\nfrom co3133.models.heads import LinearHead",
        """
print("probabilities", softmax_probabilities(logits[:2]))
print("labels", multiclass_predictions(logits[:2]))
""",
    )
    head_task(
        "04_multilabel_classification.ipynb",
        "Multi-label head",
        "Đầu ra nhiều nhãn",
        """
logits = LinearHead(6, 3)(torch.randn(7, 6))
targets = torch.randint(0, 2, (7, 3)).float()
print("loss", float(nn.BCEWithLogitsLoss()(logits, targets)))
""",
        "from co3133.evaluation.decisions import multilabel_predictions, sigmoid_probabilities\nfrom co3133.models.heads import LinearHead",
        """
print("probabilities", sigmoid_probabilities(logits[:2]))
print("labels", multilabel_predictions(logits[:2], threshold=0.5))
""",
    )


def main() -> None:
    fundamentals()
    architecture()
    adapters()
    encoders()
    aggregation()
    heads()
    from experiment_parts import experiments, write_sample_index, write_site

    experiments()
    write_sample_index()
    write_site()


if __name__ == "__main__":
    main()

