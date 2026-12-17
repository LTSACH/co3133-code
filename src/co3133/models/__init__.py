"""Model components."""

from co3133.models.adapters import (
    BagOfWords,
    FlattenAdapter,
    IdentityAdapter,
    LinearProjection,
    PatchEmbedding,
    TimeSeriesProjection,
    TokenEmbedding,
)
from co3133.models.aggregation import (
    AttentionPooling,
    CLSTokenSelection,
    FlattenAggregation,
    GlobalAveragePooling,
    IdentityAggregation,
    LastValidState,
    MaxPooling,
    MeanPooling,
)
from co3133.models.classifier import Classifier
from co3133.models.encoders import (
    CNNEncoder,
    GRUEncoder,
    LSTMEncoder,
    LinearEncoder,
    MambaEncoder,
    MLPEncoder,
    RNNEncoder,
    TransformerEncoder,
)
from co3133.models.heads import LinearHead

__all__ = [
    "AttentionPooling",
    "BagOfWords",
    "CLSTokenSelection",
    "CNNEncoder",
    "Classifier",
    "FlattenAdapter",
    "FlattenAggregation",
    "GRUEncoder",
    "GlobalAveragePooling",
    "IdentityAdapter",
    "IdentityAggregation",
    "LSTMEncoder",
    "LastValidState",
    "LinearEncoder",
    "LinearHead",
    "LinearProjection",
    "MLPEncoder",
    "MambaEncoder",
    "MaxPooling",
    "MeanPooling",
    "PatchEmbedding",
    "RNNEncoder",
    "TimeSeriesProjection",
    "TokenEmbedding",
    "TransformerEncoder",
]
