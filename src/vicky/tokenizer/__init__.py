import typing

import numpy as np
from attrs import define
from numpy import typing as npt

from .options import TokenizerID

if typing.TYPE_CHECKING:
    from ..config import ExperimentOptions


@define
class TokenizerResult:
    train_tokens: npt.NDArray[np.int32]
    test_tokens: npt.NDArray[np.int32]


class Tokenizer(typing.Protocol):
    def tokenize(
        self, experiment_options: "ExperimentOptions", retrain_models: bool
    ) -> TokenizerResult: ...


def get_tokenizer(tokenizer_id: TokenizerID) -> Tokenizer:
    if tokenizer_id == "classical":
        from . import classic_vqvae as tokenizer

        return tokenizer
    if tokenizer_id == "k_means":
        from .k_means_vqvae import tokenizer as tokenizer

        return tokenizer
    if tokenizer_id == "cnn":
        from .k_means_vqvae import tokenizer_cnn as tokenizer

        return tokenizer
    if tokenizer_id == "trivial":
        from . import trivial as tokenizer

        return tokenizer
    if tokenizer_id in {"bucket", "sax"}:
        raise KeyError(
            f"{tokenizer_id} tokenizer is supported via run_motor_experiment baseline flow"
        )
    raise KeyError(tokenizer_id)
