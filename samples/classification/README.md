# Classification tutorials

Reusable code lives in `src/co3133`. These notebooks explain the pieces and run the experiments.

Install the package, then open a notebook from the repository root:

```bash
python -m pip install -e ".[dev]"
jupyter lab
```

The same notebooks install the package from GitHub when they are opened in Google Colab.

## Fundamentals

- [Binary classification](01_fundamentals/01_binary_classification.ipynb) — `src/co3133/data/mnist.py`
- [Multi-class classification](01_fundamentals/02_multiclass_classification.ipynb) — `src/co3133/models/classifier.py`
- [Multi-label classification](01_fundamentals/03_multilabel_classification.ipynb) — `src/co3133/data/mnist.py`
- [Logits and probabilities](01_fundamentals/04_logits_and_probabilities.ipynb) — `src/co3133/evaluation/decisions.py`
- [Loss functions](01_fundamentals/05_loss_functions.ipynb) — `src/co3133/training/trainer.py`
- [Evaluation metrics](01_fundamentals/06_evaluation_metrics.ipynb) — `src/co3133/evaluation/metrics.py`

## Model architecture

- [Classification architecture](02_model_architecture/01_classification_architecture.ipynb) — `src/co3133/models/classifier.py`
- [Linear classifier](02_model_architecture/02_linear_classifier.ipynb) — `src/co3133/models/classifier.py`
- [Composable classifier](02_model_architecture/03_composable_classifier.ipynb) — `src/co3133/training/trainer.py`

## Input adapters

- [Vector adapter](03_input_adapters/01_vector_adapter.ipynb) — `src/co3133/models/adapters.py`
- [Image adapter](03_input_adapters/02_image_adapter.ipynb) — `src/co3133/models/adapters.py`
- [Patch embedding](03_input_adapters/03_patch_embedding.ipynb) — `src/co3133/models/adapters.py`
- [Token embedding](03_input_adapters/04_token_embedding.ipynb) — `src/co3133/models/adapters.py`
- [Time-series projection](03_input_adapters/05_time_series_projection.ipynb) — `src/co3133/models/adapters.py`

## Feature encoders

- [Linear encoder](04_feature_encoders/01_linear_encoder.ipynb) — `src/co3133/models/encoders.py`
- [MLP encoder](04_feature_encoders/02_mlp_encoder.ipynb) — `src/co3133/models/encoders.py`
- [CNN encoder](04_feature_encoders/03_cnn_encoder.ipynb) — `src/co3133/models/encoders.py`
- [RNN encoder](04_feature_encoders/04_rnn_encoder.ipynb) — `src/co3133/models/encoders.py`
- [LSTM encoder](04_feature_encoders/05_lstm_encoder.ipynb) — `src/co3133/models/encoders.py`
- [GRU encoder](04_feature_encoders/06_gru_encoder.ipynb) — `src/co3133/models/encoders.py`
- [Transformer encoder](04_feature_encoders/07_transformer_encoder.ipynb) — `src/co3133/models/encoders.py`
- [Mamba encoder](04_feature_encoders/08_mamba_encoder.ipynb) — `src/co3133/models/encoders.py`

## Feature aggregation

- [Identity](05_feature_aggregation/01_identity.ipynb) — `src/co3133/models/aggregation.py`
- [Flatten](05_feature_aggregation/02_flatten.ipynb) — `src/co3133/models/aggregation.py`
- [Global average pooling](05_feature_aggregation/03_global_average_pooling.ipynb) — `src/co3133/models/aggregation.py`
- [Mean and max pooling](05_feature_aggregation/04_mean_max_pooling.ipynb) — `src/co3133/models/aggregation.py`
- [Last valid state](05_feature_aggregation/05_last_valid_state.ipynb) — `src/co3133/models/aggregation.py`
- [CLS token](05_feature_aggregation/06_cls_token.ipynb) — `src/co3133/models/aggregation.py`
- [Attention pooling](05_feature_aggregation/07_attention_pooling.ipynb) — `src/co3133/models/aggregation.py`

## Classification heads

- [Linear head](06_classification_heads/01_linear_head.ipynb) — `src/co3133/models/heads.py`
- [Binary head](06_classification_heads/02_binary_classification.ipynb) — `src/co3133/evaluation/decisions.py`
- [Multi-class head](06_classification_heads/03_multiclass_classification.ipynb) — `src/co3133/evaluation/decisions.py`
- [Multi-label head](06_classification_heads/04_multilabel_classification.ipynb) — `src/co3133/evaluation/decisions.py`

## Experiments

- [MNIST linear](07_experiments/01_mnist_linear.ipynb) — `src/co3133/models/classifier.py`
- [MNIST MLP](07_experiments/02_mnist_mlp.ipynb) — `src/co3133/models/encoders.py`
- [MNIST CNN](07_experiments/03_mnist_cnn.ipynb) — `src/co3133/models/encoders.py`
- [MNIST Transformer](07_experiments/04_mnist_transformer.ipynb) — `src/co3133/models/encoders.py`
- [MNIST comparison](07_experiments/05_mnist_model_comparison.ipynb) — `src/co3133/evaluation/metrics.py`
- [BBC News bag of words](07_experiments/06_bbc_news_bow_mlp.ipynb) — `src/co3133/models/adapters.py`
- [BBC News LSTM](07_experiments/07_bbc_news_lstm.ipynb) — `src/co3133/models/encoders.py`
- [BBC News GRU](07_experiments/08_bbc_news_gru.ipynb) — `src/co3133/models/encoders.py`
- [BBC News Transformer](07_experiments/09_bbc_news_transformer.ipynb) — `src/co3133/models/encoders.py`
- [BBC News comparison](07_experiments/10_bbc_news_model_comparison.ipynb) — `src/co3133/evaluation/metrics.py`
