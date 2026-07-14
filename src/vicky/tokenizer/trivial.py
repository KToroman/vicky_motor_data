import numpy as np
import numpy.typing as npt

from .. import ucr
from ..config import *
from . import TokenizerResult


def to_tokens(
    data: npt.NDArray[np.float32],
    experiment_options: ExperimentOptions,
    chunk_size: int = 1_000_000,
) -> npt.NDArray[np.int32]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")

    vocab_size = int(experiment_options.vqvae_options.vocabulary_size)
    arr = np.asarray(data, dtype=np.float32).reshape(-1)
    out = np.empty(arr.shape, dtype=np.int32)

    for start in range(0, arr.shape[0], chunk_size):
        end = min(start + chunk_size, arr.shape[0])
        chunk = np.array(arr[start:end], dtype=np.float32, copy=True)
        np.clip(chunk, 0.0, 0.9999999, out=chunk)
        chunk *= vocab_size
        out[start:end] = chunk.astype(np.int32)

    return out


def tokenize(
    experiment_options: ExperimentOptions, retrain_models: bool
) -> TokenizerResult:
    dataset_id = experiment_options.dataset_id
    dataset = ucr.find_dataset(dataset_id)

    test_data = ucr.read_test_dataset(dataset, True)
    train_data = ucr.read_train_dataset(dataset, True)

    return TokenizerResult(
        train_tokens=to_tokens(train_data, experiment_options),
        test_tokens=to_tokens(test_data, experiment_options),
    )
