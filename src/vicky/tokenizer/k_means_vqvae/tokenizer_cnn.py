import math
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from keras import Model
from numpy import typing as npt

from vicky.config import ExperimentOptions
from vicky.tokenizer import TokenizerResult

from ... import ucr
from ..options import MapperFunctionName
from ..window_cache import prepare_segment_window_cache
from ...diagnostics import append_jsonl
from ..windowing import (
    get_bin_edges,
    get_windows_for_segments,
)
from .config import cdf_image_config
from .models.vqvae_cnn import build_model
from .train import train_model


def _tokenize_cached_series(
    model: Model,
    ds: npt.NDArray[np.float32],
    cache_dir: Path,
    stride: int,
    mapper: MapperFunctionName,
    window_size: int,
    mapper_params: dict,
    batch_size: int = 512,
) -> npt.NDArray[np.int32]:
    print(
        "[phase] starting dataset caching for quantization "
        f"mapper={mapper} stride={stride} window_size={window_size} "
        f"cache_dir={cache_dir}"
    )
    cache_info = prepare_segment_window_cache(
        cache_dir=cache_dir,
        ds=np.asarray(ds, dtype=np.float32),
        segment_lengths=[int(np.asarray(ds).shape[0])],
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

    ds_windows = (
        tf.data.TFRecordDataset(
            [str(cache_info.train_path)],
            num_parallel_reads=tf.data.AUTOTUNE,
        )
        .map(_parse_window, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(max(1, int(batch_size)), drop_remainder=False)
        .prefetch(tf.data.AUTOTUNE)
    )
    print(
        "[phase] starting quantization (cached windows) "
        f"windows={int(cache_info.train_count)}"
    )
    z = model.predict(ds_windows)
    print("[phase] finished quantization (cached windows)")
    return np.asarray(z[-1], dtype=np.int32).reshape(-1)


def _tokenize(
    model: Model,
    data,
    reconstruction_error_threshold: float | None = None,
    masking_token_id: int | None = None,
) -> npt.NDArray[np.int32]:
    print("[phase] starting quantization (direct windows)")
    z = model.predict(data)
    indices = np.asarray(z[-1], dtype=np.int32).reshape(-1)
    if reconstruction_error_threshold is None:
        return indices

    if masking_token_id is None:
        raise ValueError(
            "masking_token_id must be set when reconstruction_error_threshold is used"
        )

    n = len(indices)
    reconstruction = np.asarray(z[0], dtype=np.float32).reshape(n, -1)
    expected = np.asarray(data, dtype=np.float32).reshape(n, -1)
    reconstruction_error = np.mean((reconstruction - expected) ** 2, axis=1)
    mask = reconstruction_error > reconstruction_error_threshold
    indices[mask] = np.int32(masking_token_id)
    print("[phase] finished quantization (direct windows)")
    return indices


def tokenize(
    experiment_options: ExperimentOptions, retrain_models: bool
) -> TokenizerResult:
    print(
        "[phase] starting tokenization "
        f"tokenizer=cnn mapper={experiment_options.vqvae_options.window_mapper}"
    )

    dataset_id = experiment_options.dataset_id
    dataset = ucr.find_dataset(dataset_id)
    model = get_vqvae_model(experiment_options, retrain_models)
    model.load_weights(experiment_options.tokenizer_weights_path)
    vqvae_opt = experiment_options.vqvae_options
    train_series = np.asarray(ucr.read_train_dataset(dataset, True), dtype=np.float32)
    all_series = np.asarray(ucr.read_test_dataset(dataset, True), dtype=np.float32)

    threshold = vqvae_opt.threshold_for_masking_token
    masking_token_id: int | None = None
    if threshold is not None:
        masking_token_id = vqvae_opt.vocabulary_size
        if experiment_options.transformer_options.vocab_sz <= masking_token_id:
            raise ValueError(
                "transformer_options.vocab_sz must be greater than "
                "vqvae_options.vocabulary_size when threshold_for_masking_token is set"
            )

    if threshold is None:
        tokenize_cache_root = experiment_options.custom_state / "tokenize_window_cache"
        all_tokens = _tokenize_cached_series(
            model=model,
            ds=all_series,
            cache_dir=tokenize_cache_root / "all",
            stride=vqvae_opt.stride,
            mapper=vqvae_opt.window_mapper,
            window_size=vqvae_opt.window_size,
            mapper_params=dict(vqvae_opt.mapper_params),
        )
        train_tokens = _tokenize_cached_series(
            model=model,
            ds=train_series,
            cache_dir=tokenize_cache_root / "train",
            stride=vqvae_opt.stride,
            mapper=vqvae_opt.window_mapper,
            window_size=vqvae_opt.window_size,
            mapper_params=dict(vqvae_opt.mapper_params),
        )
    else:
        print(
            "[phase] threshold masking enabled; using direct window path "
            f"threshold={threshold}"
        )
        train_windows = get_windows_for_segments(
            ds=train_series,
            segment_lengths=None,
            stride=vqvae_opt.stride,
            mapper=vqvae_opt.window_mapper,
            window_size=vqvae_opt.window_size,
            **vqvae_opt.mapper_params,
        )
        all_windows = get_windows_for_segments(
            ds=all_series,
            segment_lengths=None,
            stride=vqvae_opt.stride,
            mapper=vqvae_opt.window_mapper,
            window_size=vqvae_opt.window_size,
            **vqvae_opt.mapper_params,
        )
        all_tokens = _tokenize(
            model,
            data=all_windows,
            reconstruction_error_threshold=threshold,
            masking_token_id=masking_token_id,
        )
        train_tokens = _tokenize(model, data=train_windows)

    if threshold is not None and masking_token_id is not None:
        masked_count = int(np.count_nonzero(all_tokens == masking_token_id))
        total_count = int(all_tokens.shape[0])
        masked_ratio = masked_count / max(total_count, 1)
        print(
            "masking_token_summary: "
            f"token={masking_token_id} threshold={threshold} "
            f"masked={masked_count}/{total_count} ratio={masked_ratio:.6f}"
        )

    print("[phase] finished tokenization tokenizer=cnn")

    return TokenizerResult(train_tokens=train_tokens, test_tokens=all_tokens)


def get_vqvae_model(
    experiment_options: ExperimentOptions,
    retrain_models: bool,
    segment_lengths: list[int] | None = None,
    train_ds: npt.NDArray[np.float32] | None = None,
    window_cache_dir=None,
):
    weights_path = Path(experiment_options.tokenizer_weights_path)
    need_train = retrain_models or (not weights_path.exists())

    window_mapper = experiment_options.vqvae_options.window_mapper
    if window_mapper in {"cdf_image", "spectrogram", "spectogram"}:
        vqvae_opt = experiment_options.vqvae_options
        num_bins = int(vqvae_opt.mapper_params.get("num_bins", None))  # type: ignore
        timeslice_size = int(vqvae_opt.mapper_params.get("points_per_cell", None))  # type: ignore
        num_timeslices = vqvae_opt.window_size // timeslice_size
        if window_mapper == "cdf_image" and need_train:
            if train_ds is None:
                dataset_id = experiment_options.dataset_id
                dataset = ucr.find_dataset(dataset_id)
                series = ucr.read_dataset(dataset, normalize=True)
                train_ds = np.asarray(
                    series[dataset.training_start : dataset.training_end],
                    dtype=np.float32,
                )
            else:
                train_ds = np.asarray(train_ds, dtype=np.float32)
            bin_edges = get_bin_edges(train_ds, num_bins)
            vqvae_opt.mapper_params["bin_edges"] = list(bin_edges)
        config = cdf_image_config(
            experiment_params=experiment_options,
            num_timeslices=num_timeslices,
            num_bins=num_bins,
        )
        if window_mapper in {"spectrogram", "spectogram"}:
            config.model.use_cdf_layer = False
    else:
        raise ValueError(
            f"Unsupported window mapper: {experiment_options.vqvae_options.window_mapper}"
        )
    vqvae_opt = experiment_options.vqvae_options
    model = build_model(config)
    diagnostics_path = experiment_options.custom_state / "diagnostics.jsonl"

    if weights_path.exists() and not retrain_models:
        print(f"[phase] reusing tokenizer weights path={weights_path}")
        append_jsonl(
            diagnostics_path,
            "cnn_weights_reused",
            weights_path=str(weights_path),
        )
        model.load_weights(weights_path)
        return model

    if train_ds is None:
        dataset_id = experiment_options.dataset_id
        dataset = ucr.find_dataset(dataset_id)
        series = ucr.read_dataset(dataset, normalize=True)
        train_ds = np.asarray(
            series[dataset.training_start : dataset.training_end], dtype=np.float32
        )
    else:
        train_ds = np.asarray(train_ds, dtype=np.float32)

    if segment_lengths:
        validation_split = 0.2
        cache_dir = window_cache_dir or (
            experiment_options.custom_state / "window_cache"
        )
        cache_t0 = time.perf_counter()
        cache_info = prepare_segment_window_cache(
            cache_dir=cache_dir,
            ds=train_ds,
            segment_lengths=segment_lengths,
            stride=vqvae_opt.stride,
            mapper=vqvae_opt.window_mapper,
            window_size=vqvae_opt.window_size,
            mapper_params=dict(vqvae_opt.mapper_params),
            validation_split=validation_split,
        )
        append_jsonl(
            diagnostics_path,
            "cnn_cache_prepared",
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

        batch_size = max(1, int(config.training.batch_size))
        train_data_unbatched = tf.data.TFRecordDataset(
            [str(cache_info.train_path)],
            num_parallel_reads=tf.data.AUTOTUNE,
        ).map(_parse_window, num_parallel_calls=tf.data.AUTOTUNE)
        train_batches = max(1, math.ceil(int(cache_info.train_count) / batch_size))
        if cache_info.val_count > 0 and cache_info.val_path is not None:
            validation_data_unbatched = tf.data.TFRecordDataset(
                [str(cache_info.val_path)],
                num_parallel_reads=tf.data.AUTOTUNE,
            ).map(_parse_window, num_parallel_calls=tf.data.AUTOTUNE)
            val_examples = int(cache_info.val_count)
        else:
            train_count = int(cache_info.train_count)
            val_examples = max(1, min(math.ceil(train_count / 10), 1024))
            validation_data_unbatched = train_data_unbatched.take(val_examples)
        val_batches = max(1, math.ceil(val_examples / batch_size))

        train_data = train_data_unbatched.batch(batch_size, drop_remainder=False).apply(
            tf.data.experimental.assert_cardinality(train_batches)
        )
        validation_data = validation_data_unbatched.batch(
            batch_size, drop_remainder=False
        ).apply(tf.data.experimental.assert_cardinality(val_batches))
        append_jsonl(
            diagnostics_path,
            "cnn_tfdata_generator_ready",
            batch_size=batch_size,
            train_batches=train_batches,
            val_batches=val_batches,
            output_shape=[None, *cache_info.sample_shape],
        )
    else:
        windows = get_windows_for_segments(
            ds=train_ds,
            segment_lengths=segment_lengths,
            stride=vqvae_opt.stride,
            mapper=vqvae_opt.window_mapper,
            window_size=vqvae_opt.window_size,
            **vqvae_opt.mapper_params,
        )
        n_windows = int(windows.shape[0])
        if n_windows < 2:
            raise ValueError("Need at least 2 windows for train/validation split")

        validation_split = 0.2 if n_windows >= 50 else 0.0
        split_idx = int(round(n_windows * (1.0 - validation_split)))
        split_idx = min(max(split_idx, 1), n_windows - 1)
        permutation = np.random.default_rng().permutation(n_windows)
        train_windows = windows[permutation[:split_idx]]
        validation_windows = windows[permutation[split_idx:]]

        batch_size = max(1, int(config.training.batch_size))
        train_data = tf.data.Dataset.from_tensor_slices(train_windows).batch(
            batch_size, drop_remainder=False
        )
        validation_data = tf.data.Dataset.from_tensor_slices(validation_windows).batch(
            batch_size, drop_remainder=False
        )

    model, hist = train_model(
        model=model,
        config=config,
        train_data=train_data,
        validation_data=validation_data,
    )
    model.save_weights(weights_path)
    return model
