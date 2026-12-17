# CO3133 sample code

Teaching code for **CO3133 — Deep Learning and Its Applications** (*Học sâu và ứng dụng*), taught by Dr. Thanh-Sach Le.

The course website stays light and links here:

- Website: https://ltsach.github.io/co3133/
- Code: https://github.com/ltsach/co3133-code

The package is PyTorch. A classifier is four replaceable parts, and every notebook calls the same training functions.

```text
z = H(G(E(A(x))))
```

`A` is the input adapter, `E` the feature encoder, `G` the feature aggregation, and `H` the classification head. The model returns logits. The loss, the threshold, and `argmax` stay outside the model.

## Repository structure

```text
src/co3133/          reusable modules
samples/classification/   notebooks
samples/detection/        reserved
samples/segmentation/     reserved
tests/classification/     synthetic unit tests
data/                downloaded files, not committed
```

| Piece | Module |
|---|---|
| Classifier | `src/co3133/models/classifier.py` |
| Adapters | `src/co3133/models/adapters.py` |
| Encoders | `src/co3133/models/encoders.py` |
| Aggregation | `src/co3133/models/aggregation.py` |
| Heads | `src/co3133/models/heads.py` |
| Training | `src/co3133/training/trainer.py` |
| Metrics and decisions | `src/co3133/evaluation/` |
| MNIST and BBC News | `src/co3133/data/` |

## Installation

Python 3.10 or newer.

```bash
python -m pip install -e ".[dev]"
```

The core tutorials need PyTorch, torchvision, pandas, gdown, matplotlib, and numpy. They do not need `mamba-ssm`.

## Local execution

From the repository root, after the editable install:

```bash
jupyter lab
```

Open any notebook under `samples/classification/`. A notebook does not ask you to upload source files, edit `sys.path`, or mount Google Drive. Downloaded datasets and checkpoints stay in `data/`, `checkpoints/`, and `outputs/`, which are gitignored.

## Google Colab

Use **Runtime → Run all** in a new session with network access. The first cell installs the package only when Colab is detected:

```python
%pip install -q "git+https://github.com/ltsach/co3133-code.git@main"
```

That line is also available from the course website as **Open in Colab**. There is no package tag yet, so the notebooks track the `main` branch. When a tag such as `v1.0.0` exists, the install line can pin it.

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

Experiment notebooks set `EPOCHS = 1` so a fresh session can finish. Increase `EPOCHS` for a longer run. The comparison tables are computed by the notebook; they are not stored in the repository.

## Dataset preparation

**MNIST** is downloaded by torchvision into `data/` the first time a notebook calls `mnist_loaders`. Each image is `(1, 28, 28)`. Labels are digits 0–9. Ten percent of the official training set, seed 0, becomes validation. The official test split is not used to choose hyperparameters or thresholds.

**BBC News** is `bbc-news.csv`, cached in `data/`. The loader uses `gdown` and Google Drive file id `1Rn5yjsOpA6MGNvFnmarIcD3Bb2u2wniO`. If that download fails, the notebook stops. It does not switch to another text dataset. The vocabulary is built from the training articles only. Padding id is 0 and the unknown-token id is 1. A mask uses 1 for a real token.

The binary MNIST notebook uses a derived label, digit 0 versus the rest. The multilabel notebook uses three teaching labels: even, greater than 4, and zero. Those labels are not the original MNIST annotation.

## Classification architecture

```python
history = fit(
    model=model,
    train_loader=train_loader,
    val_loader=val_loader,
    criterion=criterion,
    optimizer=optimizer,
    epochs=10,
    device=device,
)
```

`fit` calls `train_epoch` and `validate_epoch`, keeps the weights with the lowest validation loss, and can take a scheduler or early stopping. Sequence models receive `mask` and `lengths` only when the component declares them, so `nn.Flatten`, `nn.Identity`, and `nn.Linear` still work.

| Task | Logits | Loss | Decision |
|---|---|---|---|
| Binary | `(B, 1)` | `BCEWithLogitsLoss` | threshold on the sigmoid |
| Multi-class | `(B, K)` | `CrossEntropyLoss` | `argmax` |
| Multi-label | `(B, K)` | `BCEWithLogitsLoss` | an independent threshold on each sigmoid |

Do not apply sigmoid before `BCEWithLogitsLoss` or softmax before `CrossEntropyLoss`.

## Tutorial index

Component notebooks explain one piece, usually on a synthetic tensor or a single batch. Experiment notebooks train on MNIST or BBC News.

| Tutorial | Notebook | Python module | Colab |
|---|---|---|---|
| Binary classification | [notebook](samples/classification/01_fundamentals/01_binary_classification.ipynb) | `data/mnist.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/01_fundamentals/01_binary_classification.ipynb) |
| Multi-class classification | [notebook](samples/classification/01_fundamentals/02_multiclass_classification.ipynb) | `models/classifier.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/01_fundamentals/02_multiclass_classification.ipynb) |
| Multi-label classification | [notebook](samples/classification/01_fundamentals/03_multilabel_classification.ipynb) | `data/mnist.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/01_fundamentals/03_multilabel_classification.ipynb) |
| Logits and probabilities | [notebook](samples/classification/01_fundamentals/04_logits_and_probabilities.ipynb) | `evaluation/decisions.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/01_fundamentals/04_logits_and_probabilities.ipynb) |
| Loss functions | [notebook](samples/classification/01_fundamentals/05_loss_functions.ipynb) | `training/trainer.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/01_fundamentals/05_loss_functions.ipynb) |
| Evaluation metrics | [notebook](samples/classification/01_fundamentals/06_evaluation_metrics.ipynb) | `evaluation/metrics.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/01_fundamentals/06_evaluation_metrics.ipynb) |
| Classification architecture | [notebook](samples/classification/02_model_architecture/01_classification_architecture.ipynb) | `models/classifier.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/02_model_architecture/01_classification_architecture.ipynb) |
| Linear classifier | [notebook](samples/classification/02_model_architecture/02_linear_classifier.ipynb) | `models/classifier.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/02_model_architecture/02_linear_classifier.ipynb) |
| Composable classifier | [notebook](samples/classification/02_model_architecture/03_composable_classifier.ipynb) | `training/trainer.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/02_model_architecture/03_composable_classifier.ipynb) |
| Vector adapter | [notebook](samples/classification/03_input_adapters/01_vector_adapter.ipynb) | `models/adapters.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/03_input_adapters/01_vector_adapter.ipynb) |
| Image adapter | [notebook](samples/classification/03_input_adapters/02_image_adapter.ipynb) | `models/adapters.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/03_input_adapters/02_image_adapter.ipynb) |
| Patch embedding | [notebook](samples/classification/03_input_adapters/03_patch_embedding.ipynb) | `models/adapters.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/03_input_adapters/03_patch_embedding.ipynb) |
| Token embedding | [notebook](samples/classification/03_input_adapters/04_token_embedding.ipynb) | `models/adapters.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/03_input_adapters/04_token_embedding.ipynb) |
| Time-series projection | [notebook](samples/classification/03_input_adapters/05_time_series_projection.ipynb) | `models/adapters.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/03_input_adapters/05_time_series_projection.ipynb) |
| Linear encoder | [notebook](samples/classification/04_feature_encoders/01_linear_encoder.ipynb) | `models/encoders.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/04_feature_encoders/01_linear_encoder.ipynb) |
| MLP encoder | [notebook](samples/classification/04_feature_encoders/02_mlp_encoder.ipynb) | `models/encoders.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/04_feature_encoders/02_mlp_encoder.ipynb) |
| CNN encoder | [notebook](samples/classification/04_feature_encoders/03_cnn_encoder.ipynb) | `models/encoders.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/04_feature_encoders/03_cnn_encoder.ipynb) |
| RNN encoder | [notebook](samples/classification/04_feature_encoders/04_rnn_encoder.ipynb) | `models/encoders.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/04_feature_encoders/04_rnn_encoder.ipynb) |
| LSTM encoder | [notebook](samples/classification/04_feature_encoders/05_lstm_encoder.ipynb) | `models/encoders.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/04_feature_encoders/05_lstm_encoder.ipynb) |
| GRU encoder | [notebook](samples/classification/04_feature_encoders/06_gru_encoder.ipynb) | `models/encoders.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/04_feature_encoders/06_gru_encoder.ipynb) |
| Transformer encoder | [notebook](samples/classification/04_feature_encoders/07_transformer_encoder.ipynb) | `models/encoders.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/04_feature_encoders/07_transformer_encoder.ipynb) |
| Mamba encoder | [notebook](samples/classification/04_feature_encoders/08_mamba_encoder.ipynb) | `models/encoders.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/04_feature_encoders/08_mamba_encoder.ipynb) |
| Identity aggregation | [notebook](samples/classification/05_feature_aggregation/01_identity.ipynb) | `models/aggregation.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/05_feature_aggregation/01_identity.ipynb) |
| Flatten aggregation | [notebook](samples/classification/05_feature_aggregation/02_flatten.ipynb) | `models/aggregation.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/05_feature_aggregation/02_flatten.ipynb) |
| Global average pooling | [notebook](samples/classification/05_feature_aggregation/03_global_average_pooling.ipynb) | `models/aggregation.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/05_feature_aggregation/03_global_average_pooling.ipynb) |
| Mean and max pooling | [notebook](samples/classification/05_feature_aggregation/04_mean_max_pooling.ipynb) | `models/aggregation.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/05_feature_aggregation/04_mean_max_pooling.ipynb) |
| Last valid state | [notebook](samples/classification/05_feature_aggregation/05_last_valid_state.ipynb) | `models/aggregation.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/05_feature_aggregation/05_last_valid_state.ipynb) |
| CLS token | [notebook](samples/classification/05_feature_aggregation/06_cls_token.ipynb) | `models/aggregation.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/05_feature_aggregation/06_cls_token.ipynb) |
| Attention pooling | [notebook](samples/classification/05_feature_aggregation/07_attention_pooling.ipynb) | `models/aggregation.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/05_feature_aggregation/07_attention_pooling.ipynb) |
| Linear head | [notebook](samples/classification/06_classification_heads/01_linear_head.ipynb) | `models/heads.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/06_classification_heads/01_linear_head.ipynb) |
| Binary head | [notebook](samples/classification/06_classification_heads/02_binary_classification.ipynb) | `evaluation/decisions.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/06_classification_heads/02_binary_classification.ipynb) |
| Multi-class head | [notebook](samples/classification/06_classification_heads/03_multiclass_classification.ipynb) | `evaluation/decisions.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/06_classification_heads/03_multiclass_classification.ipynb) |
| Multi-label head | [notebook](samples/classification/06_classification_heads/04_multilabel_classification.ipynb) | `evaluation/decisions.py` | [Colab](https://colab.research.google.com/github/ltsach/co3133-code/blob/main/samples/classification/06_classification_heads/04_multilabel_classification.ipynb) |

Python paths above are relative to `src/co3133/`.

## Experiment index

Image classification, all on the same MNIST split:

| Model | Notebook |
|---|---|
| Linear | [01_mnist_linear.ipynb](samples/classification/07_experiments/01_mnist_linear.ipynb) |
| MLP | [02_mnist_mlp.ipynb](samples/classification/07_experiments/02_mnist_mlp.ipynb) |
| CNN | [03_mnist_cnn.ipynb](samples/classification/07_experiments/03_mnist_cnn.ipynb) |
| Transformer | [04_mnist_transformer.ipynb](samples/classification/07_experiments/04_mnist_transformer.ipynb) |
| Comparison | [05_mnist_model_comparison.ipynb](samples/classification/07_experiments/05_mnist_model_comparison.ipynb) |

Text classification, all on the same BBC News split:

| Model | Notebook |
|---|---|
| Bag of words + MLP | [06_bbc_news_bow_mlp.ipynb](samples/classification/07_experiments/06_bbc_news_bow_mlp.ipynb) |
| LSTM | [07_bbc_news_lstm.ipynb](samples/classification/07_experiments/07_bbc_news_lstm.ipynb) |
| GRU | [08_bbc_news_gru.ipynb](samples/classification/07_experiments/08_bbc_news_gru.ipynb) |
| Transformer | [09_bbc_news_transformer.ipynb](samples/classification/07_experiments/09_bbc_news_transformer.ipynb) |
| Comparison | [10_bbc_news_model_comparison.ipynb](samples/classification/07_experiments/10_bbc_news_model_comparison.ipynb) |

A comparison notebook reports validation accuracy, macro precision, macro recall, macro F1, the trainable parameter count, the wall-clock time of `fit` (including its validation pass), and the mean inference time of one batch after warmup. GPU timing is synchronized. The test accuracy, when printed, is a final report.

## Testing

Unit tests use synthetic tensors and do not download MNIST or BBC News.

```bash
python -m pytest
```

Notebook JSON is checked in the same run. Executing a notebook is separate: open it in Jupyter, or run `jupyter nbconvert --execute` on the file you want to check.

## Adding a component

**Adapter.** Add a module in `adapters.py` whose `forward` accepts the input and, if the data are a sequence, optional `mask` and `lengths`. Return a tensor, not logits. Then add a notebook that prints the input shape and the output shape and places the adapter inside `Classifier`.

**Encoder.** Add a module in `encoders.py`. Document the input and output shapes in the docstring. Recurrent and Transformer encoders should honor a padding mask. Keep an optional dependency inside the new class, as `MambaEncoder` does, so the core notebooks still import.

**Aggregation.** Add a module in `aggregation.py` that returns the vector the head expects. Sequence reductions must ignore positions where `mask` is 0.

**Head.** Add a module in `heads.py` that returns logits. Pair it in a notebook with one loss and one decision rule. Do not put sigmoid or softmax inside the head.

**Dataset.** Add a loader under `data/` that downloads into a configurable directory, builds validation from the training data, and leaves the test split untouched. Fit any vocabulary on the training split only. Return tensors the existing trainer can unpack: `(x, y)`, `(x, y, mask)`, or `(x, y, mask, lengths)`.

**Experiment.** Create a notebook under `samples/classification/07_experiments/` that constructs a `Classifier`, calls `fit`, and reads metrics from `co3133.evaluation`. Keep the training loop in `trainer.py`. State the split, the seed, and the hyperparameters in the notebook. Add the notebook to `tools/experiment_parts.py` and run `python tools/build_notebooks.py` if you want the course website catalog to gain the link. Do not link a notebook that is not in the repository.

Detection and segmentation will get their own sample directories later. They are not part of this classification package.
