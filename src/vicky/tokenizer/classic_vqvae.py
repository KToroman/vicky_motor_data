import json
import math
import time
from pathlib import Path

import cattrs
import keras
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import tensorflow as tf
from keras import layers, ops

import vicky.ucr as ucr
from vicky.config import *

from . import TokenizerResult
from ..diagnostics import append_jsonl
from .window_cache import prepare_segment_window_cache
from .windowing import (
    count_windows_for_segments,
    get_windows,
    get_windows_for_segments,
    iter_windows_for_segments,
)

# OUTPUT_DIR = Path("vqvae")


class VectorQuantizer(layers.Layer):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        beta: float = 0.25,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.beta = beta

    def build(self, input_shape):
        self.embeddings = self.add_weight(
            name="embeddings",
            shape=(self.num_embeddings, self.embedding_dim),
            initializer="uniform",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs):
        flat_inputs = ops.reshape(inputs, (-1, self.embedding_dim))

        input_sq = ops.sum(flat_inputs * flat_inputs, axis=1, keepdims=True)
        embed_sq = ops.sum(self.embeddings * self.embeddings, axis=1)
        distances = (
            input_sq
            - 2.0 * ops.matmul(flat_inputs, ops.transpose(self.embeddings))
            + embed_sq
        )

        flat_encoding_indices = ops.argmin(distances, axis=1)
        quantized = ops.take(self.embeddings, flat_encoding_indices, axis=0)
        quantized = ops.reshape(quantized, ops.shape(inputs))
        encoding_indices = ops.reshape(flat_encoding_indices, ops.shape(inputs)[:-1])

        codebook_loss = ops.mean((quantized - ops.stop_gradient(inputs)) ** 2)
        commitment_loss = ops.mean((ops.stop_gradient(quantized) - inputs) ** 2)
        self.add_loss(codebook_loss + self.beta * commitment_loss)

        quantized = inputs + ops.stop_gradient(quantized - inputs)
        return quantized, encoding_indices


def build_tokenizer(
    vocabulary_size: int,
    layer_count: int,
    dropout_rate: float = 0.01,
    input_shape: tuple[int, ...] = (10,),
    hidden_dims: int | None = None,
    embedding_dims: int | None = None,
) -> keras.Model:
    encoder_layers = max(1, layer_count)
    decoder_layers = max(1, layer_count)
    hidden_dims = hidden_dims or input_shape[-1]
    embedding_dims = embedding_dims or hidden_dims

    inputs = keras.Input(shape=input_shape, name="inputs")
    x = layers.Flatten(name="flatten")(inputs)
    for i in range(encoder_layers):
        x = layers.Dense(hidden_dims, activation="relu", name=f"encoder_dense_{i + 1}")(
            x
        )

        x = layers.Dropout(dropout_rate, name=f"encoder_dropout_{i + 1}")(x)

    latent = layers.Dense(embedding_dims, name="latent")(x)

    quantized, codebook_indices = VectorQuantizer(
        vocabulary_size, embedding_dims, name="vector_quantizer"
    )(latent)

    x = quantized
    for i in range(decoder_layers):
        x = layers.Dense(hidden_dims, activation="relu", name=f"decoder_dense_{i + 1}")(
            x
        )
        x = layers.Dropout(dropout_rate, name=f"decoder_dropout_{i + 1}")(x)
    reconstruction = layers.Dense(
        int(np.prod(input_shape)), name="reconstruction_flat", activation="linear"
    )(x)
    reconstruction = layers.Reshape(input_shape, name="reconstruction")(reconstruction)
    codebook_indices = layers.Identity(name="codebook_indices")(codebook_indices)
    return keras.Model(
        inputs=inputs,
        outputs=[reconstruction, codebook_indices],
        name="vqvae_dense",
    )


class TimingDiagnosticsCallback(keras.callbacks.Callback):
    def __init__(self, diagnostics_path: Path) -> None:
        super().__init__()
        self.diagnostics_path = diagnostics_path
        self._epoch_start = 0.0
        self._batch_count = 0

    def on_epoch_begin(self, epoch, logs=None):
        self._epoch_start = time.perf_counter()
        self._batch_count = 0

    def on_train_batch_end(self, batch, logs=None):
        self._batch_count += 1

    def on_epoch_end(self, epoch, logs=None):
        epoch_s = time.perf_counter() - self._epoch_start
        append_jsonl(
            self.diagnostics_path,
            "classic_epoch_timing",
            epoch=int(epoch),
            epoch_duration_s=epoch_s,
            batch_count=int(self._batch_count),
            avg_batch_s=(
                (epoch_s / self._batch_count) if self._batch_count > 0 else None
            ),
            loss=(
                float(logs.get("loss"))
                if logs and logs.get("loss") is not None
                else None
            ),
            val_loss=(
                float(logs.get("val_loss"))
                if logs and logs.get("val_loss") is not None
                else None
            ),
        )


@tf.autograph.experimental.do_not_convert
def _to_reconstruction_target(x):
    return x, {"reconstruction": x}


def train_tokenizer(
    ds: npt.NDArray[np.float32],
    stride: int,
    vocabulary_size: int,
    layer_count: int,
    weights_dst: Path,
    log_dir: Path,
    retrain_models: bool,
    dropout_rate: float = 0.01,
    patience=50,
    epochs=100,
    mapper: MapperFunctionName = "raw",
    window_size: int = 10,
    segment_lengths: list[int] | None = None,
    window_cache_dir: Path | None = None,
    hidden_dims: int | None = None,
    embedding_dims: int | None = None,
    tokenizer_batch_size: int | None = None,
    tokenizer_learning_rate: float | None = None,
    **mapper_params: int | float,
) -> keras.Model:
    diagnostics_path = weights_dst.parent / "diagnostics.jsonl"
    append_jsonl(
        diagnostics_path,
        "classic_train_start",
        stride=int(stride),
        window_size=int(window_size),
        mapper=mapper,
        epochs=int(epochs),
    )
    total_windows = count_windows_for_segments(
        ds_length=int(ds.shape[0]),
        segment_lengths=segment_lengths,
        stride=stride,
        window_size=window_size,
    )
    if total_windows <= 0:
        raise ValueError("No windows available for training")

    validation_split = 0.2 if total_windows >= 50 else 0.0

    sample_window = next(
        iter_windows_for_segments(
            ds=ds,
            segment_lengths=segment_lengths,
            stride=stride,
            mapper=mapper,
            window_size=window_size,
            **mapper_params,
        ),
        None,
    )
    if sample_window is None:
        raise ValueError("No windows available for training")

    batch_size = min(256, total_windows) or 1
    if tokenizer_batch_size is not None:
        if int(tokenizer_batch_size) <= 0:
            raise ValueError("tokenizer_batch_size must be > 0 when provided")
        batch_size = int(tokenizer_batch_size)

    learning_rate = 0.001
    if tokenizer_learning_rate is not None:
        if float(tokenizer_learning_rate) <= 0.0:
            raise ValueError("tokenizer_learning_rate must be > 0 when provided")
        learning_rate = float(tokenizer_learning_rate)
    append_jsonl(
        diagnostics_path,
        "classic_batch_config",
        sample_shape=list(sample_window.shape),
        sample_bytes=int(np.prod(sample_window.shape) * np.dtype(np.float32).itemsize),
        batch_size=int(batch_size),
        learning_rate=float(learning_rate),
    )

    model = build_tokenizer(
        vocabulary_size=vocabulary_size,
        layer_count=layer_count,
        dropout_rate=dropout_rate,
        embedding_dims=embedding_dims,
        hidden_dims=hidden_dims,
        input_shape=sample_window.shape,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss=["mse", None],
    )
    try:
        if weights_dst.exists() and not retrain_models:
            print(f"[phase] reusing tokenizer weights path={weights_dst}")
            append_jsonl(
                diagnostics_path,
                "classic_weights_reused",
                weights_path=str(weights_dst),
            )
            model.load_weights(weights_dst)
            return model
    except Exception as exc:
        if not retrain_models:
            raise RuntimeError(
                "Failed to load existing tokenizer weights while retrain_models=False. "
                "Model/config likely changed (e.g., vocabulary_size, embedding dims, mapper shape)."
            ) from exc
        import traceback

        traceback.print_exc()

    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss" if validation_split > 0.0 else "loss",
        patience=patience,
        restore_best_weights=True,
        start_from_epoch=min(30, patience * 2),
    )
    tensorboard_log_dir = log_dir
    tensorboard_log_dir.mkdir(parents=True, exist_ok=True)
    tensorboard = keras.callbacks.TensorBoard(
        log_dir=str(tensorboard_log_dir),
        histogram_freq=0,
        write_graph=False,
        update_freq="epoch",
        profile_batch=0,
    )
    model.summary()

    if segment_lengths:
        cache_dir = window_cache_dir or (weights_dst.parent / "window_cache")
        cache_t0 = time.perf_counter()
        cache_info = prepare_segment_window_cache(
            cache_dir=cache_dir,
            ds=ds,
            segment_lengths=segment_lengths,
            stride=stride,
            mapper=mapper,
            window_size=window_size,
            mapper_params=dict(mapper_params),
            validation_split=validation_split,
        )
        append_jsonl(
            diagnostics_path,
            "classic_cache_prepared",
            duration_s=time.perf_counter() - cache_t0,
            train_count=int(cache_info.train_count),
            val_count=int(cache_info.val_count),
            sample_shape=list(cache_info.sample_shape),
            train_path=str(cache_info.train_path),
            val_path=str(cache_info.val_path) if cache_info.val_path else None,
        )

        feature_spec = {"x": tf.io.FixedLenFeature([], tf.string)}

        def _parse_window(record):
            parsed = tf.io.parse_single_example(record, feature_spec)
            x = tf.io.parse_tensor(parsed["x"], out_type=tf.float32)
            return tf.ensure_shape(x, cache_info.sample_shape)

        train_count = int(cache_info.train_count)
        train_ds = tf.data.TFRecordDataset(
            [str(cache_info.train_path)],
            num_parallel_reads=tf.data.AUTOTUNE,
        ).map(_parse_window, num_parallel_calls=tf.data.AUTOTUNE)

        train_ds = (
            train_ds.shuffle(min(8192, train_count), reshuffle_each_iteration=True)
            .batch(batch_size, drop_remainder=True)
            .repeat()
        )
        train_ds = train_ds.map(
            _to_reconstruction_target,
            num_parallel_calls=tf.data.AUTOTUNE,
        ).prefetch(tf.data.AUTOTUNE)

        val_ds = None
        if cache_info.val_count > 0 and cache_info.val_path is not None:
            val_ds = (
                tf.data.TFRecordDataset(
                    [str(cache_info.val_path)],
                    num_parallel_reads=tf.data.AUTOTUNE,
                )
                .map(_parse_window, num_parallel_calls=tf.data.AUTOTUNE)
                .batch(batch_size, drop_remainder=True)
                .repeat()
            )
            val_ds = val_ds.map(
                _to_reconstruction_target,
                num_parallel_calls=tf.data.AUTOTUNE,
            ).prefetch(tf.data.AUTOTUNE)

        train_fit_t0 = time.perf_counter()
        model.fit(
            train_ds,
            epochs=epochs,
            validation_data=val_ds,
            steps_per_epoch=math.ceil(train_count / batch_size),
            validation_steps=(
                math.ceil(cache_info.val_count / batch_size)
                if cache_info.val_count > 0
                else None
            ),
            callbacks=[
                early_stopping,
                tensorboard,
                TimingDiagnosticsCallback(diagnostics_path=diagnostics_path),
            ],
            verbose=0,  # type: ignore
        )
        append_jsonl(
            diagnostics_path,
            "classic_fit_complete",
            duration_s=time.perf_counter() - train_fit_t0,
            train_steps=math.ceil(train_count / batch_size),
            val_steps=(
                math.ceil(cache_info.val_count / batch_size)
                if cache_info.val_count > 0
                else None
            ),
        )
    else:
        windows = get_windows_for_segments(
            ds=ds,
            segment_lengths=segment_lengths,
            stride=stride,
            mapper=mapper,
            window_size=window_size,
            **mapper_params,
        )
        train_fit_t0 = time.perf_counter()
        model.fit(
            windows,
            {"reconstruction": windows},
            shuffle=True,
            batch_size=batch_size,
            epochs=epochs,
            validation_split=validation_split,
            callbacks=[
                early_stopping,
                tensorboard,
                TimingDiagnosticsCallback(diagnostics_path=diagnostics_path),
            ],
            verbose=0,  # type: ignore
        )
        append_jsonl(
            diagnostics_path,
            "classic_fit_complete",
            duration_s=time.perf_counter() - train_fit_t0,
            train_steps=math.ceil(int(windows.shape[0]) / batch_size),
            val_steps=None,
        )
    model.save_weights(weights_dst)
    append_jsonl(
        diagnostics_path,
        "classic_train_end",
        weights_path=str(weights_dst),
    )
    return model


def _tokenize(
    ds: npt.NDArray[np.float32],
    stride: int,
    model: keras.Model,
    mapper: MapperFunctionName,
    window_size: int,
    reconstruction_error_threshold: float | None = None,
    masking_token_id: int | None = None,
    **mapper_params: int | float,
) -> npt.NDArray[np.int32]:
    if ds.ndim != 1:
        raise ValueError("ds must be a one-dimensional vector")
    if stride <= 0:
        raise ValueError("stride must be > 0")

    # window_size = model.input_shape[-1]
    if not isinstance(window_size, int) or window_size <= 0:
        raise ValueError("model must have a fixed positive input window size")
    if ds.shape[0] < window_size:
        raise ValueError("ds length must be >= model window size")
    windows = get_windows(ds, stride, mapper, window_size, **mapper_params)

    # windows = np.lib.stride_tricks.sliding_window_view(
    #     ds, window_shape=window_size
    # )[::stride]
    # windows = windows.astype(np.float32, copy=False)
    batch_size = min(1024, windows.shape[0]) or 1
    outputs = model.predict(windows, batch_size=batch_size, verbose=0)  # type: ignore
    codebook_indices = outputs[1] if isinstance(outputs, (list, tuple)) else outputs
    indices = np.asarray(codebook_indices, dtype=np.int32).reshape(-1)

    if reconstruction_error_threshold is None:
        return indices

    if masking_token_id is None:
        raise ValueError(
            "masking_token_id must be set when reconstruction_error_threshold is used"
        )

    n = len(indices)
    reconstruction = np.asarray(outputs[0], dtype=np.float32).reshape(n, -1)
    expected = windows.astype(np.float32).reshape(n, -1)
    reconstruction_error = np.mean((reconstruction - expected) ** 2, axis=1)
    mask = reconstruction_error > reconstruction_error_threshold
    indices[mask] = np.int32(masking_token_id)
    return indices


def _tokenize_cached_series(
    ds: npt.NDArray[np.float32],
    stride: int,
    model: keras.Model,
    mapper: MapperFunctionName,
    window_size: int,
    cache_dir: Path,
    batch_size: int = 512,
    **mapper_params: int | float,
) -> npt.NDArray[np.int32]:
    ds = np.asarray(ds, dtype=np.float32).reshape(-1)
    cache_info = prepare_segment_window_cache(
        cache_dir=cache_dir,
        ds=ds,
        segment_lengths=[int(ds.shape[0])],
        stride=stride,
        mapper=mapper,
        window_size=window_size,
        mapper_params=dict(mapper_params),
        validation_split=0.0,
    )

    feature_spec = {"x": tf.io.FixedLenFeature([], tf.string)}

    def _parse_window(record):
        parsed = tf.io.parse_single_example(record, feature_spec)
        x = tf.io.parse_tensor(parsed["x"], out_type=tf.float32)
        return tf.ensure_shape(x, cache_info.sample_shape)

    window_ds = (
        tf.data.TFRecordDataset(
            [str(cache_info.train_path)],
            num_parallel_reads=tf.data.AUTOTUNE,
        )
        .map(_parse_window, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(max(1, int(batch_size)), drop_remainder=True)
        .prefetch(tf.data.AUTOTUNE)
    )

    outputs = model.predict(window_ds)  # type: ignore
    codebook_indices = outputs[1] if isinstance(outputs, (list, tuple)) else outputs
    return np.asarray(codebook_indices, dtype=np.int32).reshape(-1)


def get_model(experiment_options: ExperimentOptions, retrain_models: bool):
    dataset_id = experiment_options.dataset_id
    dataset = ucr.find_dataset(dataset_id)
    series = ucr.read_dataset(dataset, normalize=True)
    train_ds = np.asarray(
        series[dataset.training_start : dataset.training_end], dtype=np.float32
    )

    params = experiment_options.vqvae_options

    # export_dir = OUTPUT_DIR / f"ucr_{dataset_id}"
    # export_dir.mkdir(parents=True, exist_ok=True)

    model = train_tokenizer(
        ds=train_ds,
        stride=params.stride,
        vocabulary_size=params.vocabulary_size,
        layer_count=params.layer_count,
        dropout_rate=params.dropout_rate,
        patience=params.patience,
        retrain_models=retrain_models,
        epochs=params.epochs,
        log_dir=experiment_options.custom_state / "tokenizer_train_log",
        window_size=params.window_size,
        weights_dst=experiment_options.tokenizer_weights_path,
        mapper=params.window_mapper,
        embedding_dims=params.embedding_dims,
        hidden_dims=params.hidden_dims,
        tokenizer_batch_size=params.tokenizer_batch_size,
        tokenizer_learning_rate=params.tokenizer_learning_rate,
        **params.mapper_params,
    )

    model.summary()
    return model


def tokenize(
    experiment_options: ExperimentOptions, retrain_models: bool
) -> TokenizerResult:
    dataset_id = experiment_options.dataset_id
    dataset = ucr.find_dataset(dataset_id)
    series = ucr.read_dataset(dataset, normalize=True)
    model = get_model(experiment_options, retrain_models=retrain_models)

    params = experiment_options.vqvae_options
    all_ds = np.asarray(series, dtype=np.float32)
    train_ds = np.asarray(
        series[dataset.training_start : dataset.training_end], dtype=np.float32
    )

    threshold = params.threshold_for_masking_token
    masking_token_id: int | None = None
    if threshold is not None:
        masking_token_id = params.vocabulary_size
        if experiment_options.transformer_options.vocab_sz <= masking_token_id:
            raise ValueError(
                "transformer_options.vocab_sz must be greater than "
                "vqvae_options.vocabulary_size when threshold_for_masking_token is set"
            )

    if threshold is None:
        tokenize_cache_root = experiment_options.custom_state / "tokenize_window_cache"
        train_tokens = _tokenize_cached_series(
            ds=train_ds,
            stride=params.stride,
            model=model,
            mapper=params.window_mapper,
            window_size=params.window_size,
            cache_dir=tokenize_cache_root / "train",
            **params.mapper_params,
        )
        all_tokens = _tokenize_cached_series(
            ds=all_ds,
            stride=params.stride,
            model=model,
            mapper=params.window_mapper,
            window_size=params.window_size,
            cache_dir=tokenize_cache_root / "all",
            **params.mapper_params,
        )
    else:
        train_tokens = _tokenize(
            ds=train_ds,
            stride=params.stride,
            model=model,
            mapper=params.window_mapper,
            window_size=params.window_size,
            **params.mapper_params,
        )
        all_tokens = _tokenize(
            ds=all_ds,
            stride=params.stride,
            model=model,
            mapper=params.window_mapper,
            window_size=params.window_size,
            reconstruction_error_threshold=threshold,
            masking_token_id=masking_token_id,
            **params.mapper_params,
        )

    if threshold is not None and masking_token_id is not None:
        masked_count = int(np.count_nonzero(all_tokens == masking_token_id))
        total_count = int(all_tokens.shape[0])
        masked_ratio = masked_count / max(total_count, 1)
        print(
            "masking_token_summary: "
            f"token={masking_token_id} threshold={threshold} "
            f"masked={masked_count}/{total_count} ratio={masked_ratio:.6f}"
        )

    return TokenizerResult(train_tokens=train_tokens, test_tokens=all_tokens)
