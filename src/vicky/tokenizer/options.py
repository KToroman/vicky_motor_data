from typing import Any, Literal

import attrs


type MapperFunctionName = Literal[
    "raw",
    "mean_std",
    "cdf_image",
    "spectrogram",
    "pdf",
]
type TokenizerID = Literal[
    "classical",
    "k_means",
    "trivial",
    "cnn",
    "bucket",
    "sax",
]


@attrs.define
class VQVAEParams:
    vocabulary_size: int
    layer_count: int
    dropout_rate: float

    epochs: int
    patience: int = 5
    stride: int = 1
    window_size: int = 1
    window_mapper: MapperFunctionName = "raw"
    mapper_params: dict[str, Any] = attrs.field(factory=dict)
    tokenizer: TokenizerID = "classical"
    hidden_dims: int | None = None
    embedding_dims: int | None = None
    threshold_for_masking_token: float | None = None
    tokenizer_batch_size: int | None = None
    tokenizer_learning_rate: float | None = None


__all__ = ["MapperFunctionName", "TokenizerID", "VQVAEParams"]
