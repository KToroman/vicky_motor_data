import argparse
import concurrent.futures
import copy
import glob
import json
import os
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import matplotlib.pyplot as plt
import numpy as np
import tqdm

from .anomaly_detection import build_model as build_anomaly_model
from .baseline_tokenizers import SAXTokenizer, SimpleBucketingTokenizer
from .anomaly_detection import run_anomaly_analysis
from .experiments.motor_experiment import load_motor_experiment
from .matlab_motor import MatlabMotorDatasetAdapter
from .diagnostics import append_jsonl, bytes_to_mib
from .tokenizer import trivial as trivial_tokenizer
from .tokenizer.classic_vqvae import train_tokenizer
from .tokenizer.k_means_vqvae import tokenizer as kmeans_tokenizer
from .tokenizer.k_means_vqvae import tokenizer_cnn as cnn_tokenizer
from .tokenizer.window_cache import prepare_segment_window_cache
from .tokenizer.windowing import get_bin_edges, iter_windows_for_segments

os.environ["TF_CPP_MIN_VLOG_LEVEL"] = "2"


def _tokenizer_uses_weights(tokenizer_id: str) -> bool:
    return tokenizer_id in {"classical", "k_means", "cnn"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train classic VQ-VAE on extracted motor signal runs"
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Motor experiment config paths or glob patterns.",
    )
    parser.add_argument(
        "-r",
        "--retrain-models",
        action="store_true",
        help="Force retraining even if tokenizer weights already exist.",
    )
    parser.add_argument(
        "-j",
        "--parallel-experiments",
        type=int,
        default=max(1, os.cpu_count() or 1),
        help="Number of motor configs to run in parallel. Defaults to CPU count.",
    )
    parser.add_argument(
        "--prepare-cache-only",
        action="store_true",
        help="Build window TFRecord cache only and skip tokenizer training.",
    )
    parser.add_argument(
        "--per-signal-models",
        action="store_true",
        help="Train one model per monitored signal channel, each in its own output directory.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Never retrain models; require existing weights and run evaluation/report generation only.",
    )
    parser.add_argument(
        "--force-reeval",
        action="store_true",
        help="Force anomaly score regeneration even when eval.csv already exists.",
    )
    args = parser.parse_args()
    if args.parallel_experiments < 1:
        parser.error("--parallel-experiments must be at least 1")
    return args


def resolve_paths(path_patterns: list[str]) -> list[Path]:
    resolved: list[Path] = []
    seen: set[Path] = set()

    for pattern in path_patterns:
        expanded = str(Path(pattern).expanduser())
        matches = list(glob.iglob(expanded))
        candidates = matches if matches else [expanded]

        for candidate in candidates:
            path = Path(candidate).resolve()
            if path in seen:
                continue
            seen.add(path)
            resolved.append(path)

    return resolved


def _select_loads(all_loads: list[str], requested: list[str]) -> list[str]:
    if not requested:
        return list(all_loads)
    unknown = [lk for lk in requested if lk not in all_loads]
    if unknown:
        raise ValueError(f"Unknown load_keys in config: {unknown}")
    return [lk for lk in all_loads if lk in set(requested)]


def _select_runs(run_count: int, requested: list[int]) -> list[int]:
    if not requested:
        return list(range(run_count))
    unknown = [rid for rid in requested if rid < 0 or rid >= run_count]
    if unknown:
        raise ValueError(f"Invalid run_ids in config: {unknown}")
    return sorted(set(requested))


def _fit_signal_minmax_on_train_runs(
    adapter: MatlabMotorDatasetAdapter,
    fault_class: str,
    channel: str,
    load_keys: list[str],
    run_ids: list[int],
    decimation_factor: int,
    trim_start_samples: int,
    diagnostics_path: Path,
    lowpass_cutoff_hz: float | None = None,
    sample_rate_hz: float | None = None,
) -> tuple[float, float]:
    global_min = np.inf
    global_max = -np.inf
    point_count = 0
    run_count = 0

    for load_key in load_keys:
        runs = adapter.load_runs_for_load(
            fault_class=fault_class,
            load_key=load_key,
            channel=channel,
            normalize=False,
            decimation_factor=decimation_factor,
            trim_start_samples=trim_start_samples,
            lowpass_cutoff_hz=lowpass_cutoff_hz,
            sample_rate_hz=sample_rate_hz,
        )
        for run_id in run_ids:
            signal = np.asarray(runs[run_id], dtype=np.float32).reshape(-1)
            if signal.size == 0:
                continue
            global_min = float(min(global_min, float(np.min(signal))))
            global_max = float(max(global_max, float(np.max(signal))))
            point_count += int(signal.size)
            run_count += 1

    if not np.isfinite(global_min) or not np.isfinite(global_max):
        raise ValueError(
            "Could not fit normalization stats from selected healthy train runs"
        )

    append_jsonl(
        diagnostics_path,
        "normalization_fitted",
        strategy="minmax_shared_per_signal",
        channel=channel,
        fault_class=fault_class,
        train_run_count=run_count,
        train_point_count=point_count,
        fitted_min=float(global_min),
        fitted_max=float(global_max),
    )
    return float(global_min), float(global_max)


def _resolve_channel_decimation_factor(dataset_options, channel: str) -> int:
    by_signal = dict(getattr(dataset_options, "decimation_factor_by_signal", {}) or {})
    raw_value: Any = (
        by_signal.get(channel)
        if channel in by_signal
        else by_signal.get("default", by_signal.get("__default__", 1))
    )
    if raw_value is None:
        raw_value = 1
    decimation_factor = int(raw_value)
    if decimation_factor < 1:
        raise ValueError("dataset.decimation_factor_by_signal values must be >= 1")
    return decimation_factor


def _build_training_series(
    adapter: MatlabMotorDatasetAdapter,
    fault_class: str,
    channel: str,
    load_keys: list[str],
    run_ids: list[int],
    normalize: bool,
    decimation_factor: int,
    trim_start_samples: int,
    diagnostics_path: Path,
    normalization_min: float | None = None,
    normalization_max: float | None = None,
    lowpass_cutoff_hz: float | None = None,
    sample_rate_hz: float | None = None,
) -> tuple[np.ndarray, list[dict[str, int | str]]]:
    parts: list[np.ndarray] = []
    index: list[dict[str, int | str]] = []

    for load_key in load_keys:
        load_t0 = time.perf_counter()
        runs = adapter.load_runs_for_load(
            fault_class=fault_class,
            load_key=load_key,
            channel=channel,
            normalize=normalize,
            decimation_factor=decimation_factor,
            trim_start_samples=trim_start_samples,
            normalization_min=normalization_min,
            normalization_max=normalization_max,
            lowpass_cutoff_hz=lowpass_cutoff_hz,
            sample_rate_hz=sample_rate_hz,
        )
        append_jsonl(
            diagnostics_path,
            "dataset_load_key_loaded",
            load_key=load_key,
            run_count=len(runs),
            duration_s=time.perf_counter() - load_t0,
        )
        for run_id in run_ids:
            run_signal = np.asarray(runs[run_id], dtype=np.float32).reshape(-1)
            index.append(
                {
                    "fault_class": fault_class,
                    "channel": channel,
                    "load_key": load_key,
                    "run_id": int(run_id),
                    "length": int(run_signal.shape[0]),
                }
            )
            parts.append(run_signal)

    if not parts:
        raise ValueError("No runs selected for VQ-VAE training")
    concat_t0 = time.perf_counter()
    merged = np.concatenate(parts).astype(np.float32, copy=False)
    append_jsonl(
        diagnostics_path,
        "dataset_series_concatenated",
        run_count=len(parts),
        total_points=int(merged.shape[0]),
        approx_mib=bytes_to_mib(int(merged.nbytes)),
        duration_s=time.perf_counter() - concat_t0,
    )
    return merged, index


def _split_healthy_runs_for_motor_anomaly(
    run_ids: list[int],
    seed: int,
    tokenizer_run_count: int,
    transformer_train_run_count: int,
    transformer_val_run_count: int,
    healthy_test_run_count: int,
) -> dict[str, list[int]]:
    if not run_ids:
        raise ValueError("No run_ids available for healthy split")

    sorted_ids = sorted(set(int(r) for r in run_ids))
    required = (
        int(tokenizer_run_count)
        + int(transformer_train_run_count)
        + int(transformer_val_run_count)
        + int(healthy_test_run_count)
    )
    if required <= 0:
        raise ValueError("Healthy split requires at least one run")
    if required > len(sorted_ids):
        raise ValueError(
            "Not enough healthy runs for requested split "
            f"(required={required}, available={len(sorted_ids)})"
        )

    for key, value in {
        "dataset.tokenizer_run_count": tokenizer_run_count,
        "dataset.transformer_train_run_count": transformer_train_run_count,
        "dataset.transformer_val_run_count": transformer_val_run_count,
        "dataset.healthy_test_run_count": healthy_test_run_count,
    }.items():
        if int(value) < 0:
            raise ValueError(f"{key} must be >= 0")

    rng = np.random.default_rng(int(seed))
    perm = [int(x) for x in rng.permutation(np.asarray(sorted_ids, dtype=np.int32))]
    cursor = 0

    def _take(count: int) -> list[int]:
        nonlocal cursor
        out = sorted(perm[cursor : cursor + int(count)])
        cursor += int(count)
        return out

    tokenizer_runs = _take(tokenizer_run_count)
    transformer_train_runs = _take(transformer_train_run_count)
    transformer_val_runs = _take(transformer_val_run_count)
    healthy_test_runs = _take(healthy_test_run_count)

    if cursor < len(perm):
        transformer_train_runs = sorted(
            set(transformer_train_runs + [int(x) for x in perm[cursor:]])
        )

    return {
        "tokenizer_runs": tokenizer_runs,
        "transformer_train_runs": transformer_train_runs,
        "transformer_val_runs": transformer_val_runs,
        "healthy_test_runs": healthy_test_runs,
    }


def _build_multi_fault_series(
    adapter: MatlabMotorDatasetAdapter,
    fault_classes: list[str],
    channel: str,
    load_keys: list[str],
    run_ids: list[int],
    normalize: bool,
    decimation_factor: int,
    trim_start_samples: int,
    diagnostics_path: Path,
    normalization_min: float | None = None,
    normalization_max: float | None = None,
    lowpass_cutoff_hz: float | None = None,
    sample_rate_hz: float | None = None,
) -> tuple[np.ndarray, list[dict[str, int | str]]]:
    parts: list[np.ndarray] = []
    index: list[dict[str, int | str]] = []
    for fault_class in fault_classes:
        series, series_index = _build_training_series(
            adapter=adapter,
            fault_class=fault_class,
            channel=channel,
            load_keys=load_keys,
            run_ids=run_ids,
            normalize=normalize,
            decimation_factor=decimation_factor,
            trim_start_samples=trim_start_samples,
            diagnostics_path=diagnostics_path,
            normalization_min=normalization_min,
            normalization_max=normalization_max,
            lowpass_cutoff_hz=lowpass_cutoff_hz,
            sample_rate_hz=sample_rate_hz,
        )
        parts.append(series)
        index.extend(series_index)
    if not parts:
        raise ValueError("No broken-fault series built for anomaly evaluation")
    return np.concatenate(parts).astype(np.float32, copy=False), index


def _tokenize_series_with_model(
    ds: np.ndarray,
    model,
    tokenizer_id: str,
    mapper: str,
    stride: int,
    window_size: int,
    mapper_params: dict[str, Any],
    token_options,
    cache_dir: Path,
    segment_lengths: list[int] | None = None,
) -> np.ndarray:
    ds = np.asarray(ds, dtype=np.float32).reshape(-1)
    if tokenizer_id == "trivial":
        return np.asarray(
            trivial_tokenizer.to_tokens(
                ds,
                cast(Any, SimpleNamespace(vqvae_options=token_options)),
            ),
            dtype=np.int32,
        ).reshape(-1)

    if tokenizer_id == "bucket":
        if model is None:
            raise ValueError(
                "baseline tokenizer instance is required for baseline tokenization"
            )
        return np.asarray(model.transform(ds), dtype=np.int32).reshape(-1)

    if ds.shape[0] < int(window_size):
        return np.empty((0,), dtype=np.int32)

    cache_mapper = "raw" if tokenizer_id == "sax" else mapper
    cache_mapper_params: dict[str, Any] = (
        {} if tokenizer_id == "sax" else dict(mapper_params)
    )

    cache_info = prepare_segment_window_cache(
        cache_dir=cache_dir,
        ds=ds,
        segment_lengths=(
            [int(x) for x in segment_lengths] if segment_lengths else [int(ds.shape[0])]
        ),
        stride=int(stride),
        mapper=cast(Any, cache_mapper),
        window_size=int(window_size),
        mapper_params=cache_mapper_params,
        validation_split=0.0,
    )

    if tokenizer_id == "sax":
        if model is None:
            raise ValueError(
                "baseline tokenizer instance is required for baseline tokenization"
            )
        return np.asarray(
            model.transform_from_tfrecord_cache(
                train_path=cache_info.train_path,
                sample_shape=cache_info.sample_shape,
            ),
            dtype=np.int32,
        ).reshape(-1)

    if model is None:
        raise ValueError("tokenizer model is required for non-trivial tokenization")

    import tensorflow as tf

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
        .batch(512)
        .prefetch(tf.data.AUTOTUNE)
    )
    outputs = model.predict(ds_windows, verbose=0)
    codebook_indices = outputs[-1] if isinstance(outputs, (list, tuple)) else outputs
    return np.asarray(codebook_indices, dtype=np.int32).reshape(-1)


def _safe_f1(precision: float, recall: float) -> float:
    den = max(precision + recall, 1e-12)
    return float((2.0 * precision * recall) / den)


def _safe_rate(num: int, den: int) -> float:
    return float(num / max(den, 1))


def _binary_metrics_from_counts(
    tp: int,
    fp: int,
    fn: int,
) -> tuple[float, float, float]:
    precision = _safe_rate(tp, tp + fp)
    recall = _safe_rate(tp, tp + fn)
    f1 = _safe_f1(precision, recall)
    return precision, recall, f1


def _balanced_metrics_from_counts(
    tp: int,
    fp: int,
    tn: int,
    fn: int,
) -> tuple[float, float, float, float]:
    precision = _safe_rate(tp, tp + fp)
    recall = _safe_rate(tp, tp + fn)
    negative_predictive_value = _safe_rate(tn, tn + fn)
    specificity = _safe_rate(tn, tn + fp)
    balanced_precision = float((precision + negative_predictive_value) / 2.0)
    balanced_recall = float((recall + specificity) / 2.0)
    return balanced_precision, balanced_recall, negative_predictive_value, specificity


def _sliding_window_average(scores: np.ndarray, window_size: int) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float32).reshape(-1)
    if window_size <= 0:
        raise ValueError("dataset.eval_sliding_window_size must be > 0")
    if arr.shape[0] < window_size:
        return np.asarray([], dtype=np.float32)

    csum = np.cumsum(arr, dtype=np.float64)
    window_sums = csum[window_size - 1 :].copy()
    if window_size < arr.shape[0]:
        window_sums[1:] -= csum[:-window_size]
    return (window_sums / float(window_size)).astype(np.float32, copy=False)


def _aligned_sliding_window_average(
    scores: np.ndarray,
    window_size: int,
) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float32).reshape(-1)
    aligned = np.full(arr.shape, np.nan, dtype=np.float32)
    averaged = _sliding_window_average(arr, window_size)
    if averaged.size > 0:
        aligned[window_size - 1 :] = averaged
    return aligned


def _sliding_average_predictions(
    scores: np.ndarray,
    window_size: int,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(scores, dtype=np.float32).reshape(-1)
    averaged = _aligned_sliding_window_average(arr, window_size)
    predicted = np.zeros(arr.shape[0], dtype=np.bool_)
    if arr.shape[0] >= window_size:
        predicted[window_size - 1 :] = averaged[window_size - 1 :] > float(threshold)
    return averaged, predicted


def _healthy_validation_sliding_average_threshold(
    validation_score_runs: list[np.ndarray],
    window_size: int,
    stddev_multiplier: float,
) -> tuple[float, float, float, float, np.ndarray]:
    if window_size <= 0:
        raise ValueError("dataset.eval_sliding_window_size must be > 0")
    if stddev_multiplier < 0.0:
        raise ValueError("dataset.eval_sliding_stddev_multiplier must be >= 0")

    averaged_runs: list[np.ndarray] = []
    for scores in validation_score_runs:
        averaged = _sliding_window_average(scores, window_size)
        if averaged.size > 0:
            averaged_runs.append(averaged)

    if not averaged_runs:
        raise ValueError(
            "No validation runs are long enough for sliding-average thresholding "
            f"(window_size={window_size})"
        )

    averages = np.concatenate(averaged_runs).astype(np.float32, copy=False)
    mean_score = float(np.mean(averages, dtype=np.float32))
    std_score = float(np.std(averages, dtype=np.float32))
    max_score = float(np.max(averages))
    threshold = float(mean_score + (stddev_multiplier * std_score))
    return mean_score, std_score, max_score, threshold, averages


def _token_histogram(tokens: np.ndarray, vocab_size: int) -> np.ndarray:
    arr = np.asarray(tokens, dtype=np.int32).reshape(-1)
    if arr.size == 0:
        return np.zeros((max(1, int(vocab_size)),), dtype=np.int64)
    max_token = int(np.max(arr, initial=0))
    bins = max(int(vocab_size), max_token + 1, 1)
    return np.bincount(arr, minlength=bins).astype(np.int64, copy=False)


def _token_distribution_from_counts(counts: np.ndarray) -> np.ndarray:
    cnt = np.asarray(counts, dtype=np.int64).reshape(-1)
    total = int(np.sum(cnt, dtype=np.int64))
    if total <= 0:
        return np.zeros_like(cnt, dtype=np.float64)
    return cnt.astype(np.float64, copy=False) / float(total)


def _token_count_for_run(
    length: int,
    tokenizer_id: str,
    window_size: int,
    stride: int,
) -> int:
    if tokenizer_id in {"trivial", "bucket"}:
        return int(max(length, 0))
    if length < window_size:
        return 0
    return int(((length - window_size) // stride) + 1)


def _split_tokens_by_run(
    tokens: np.ndarray,
    run_index: list[dict[str, int | str]],
    tokenizer_id: str,
    window_size: int,
    stride: int,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    cursor = 0
    for item in run_index:
        length = int(item["length"])
        count = _token_count_for_run(
            length=length,
            tokenizer_id=tokenizer_id,
            window_size=window_size,
            stride=stride,
        )
        run_tokens = np.asarray(tokens[cursor : cursor + count], dtype=np.int32)
        cursor += count
        out.append(
            {
                "meta": item,
                "tokens": run_tokens,
            }
        )
    if cursor != int(np.asarray(tokens, dtype=np.int32).reshape(-1).shape[0]):
        raise ValueError(
            "Token split mismatch across run boundaries "
            f"(consumed={cursor} total={int(np.asarray(tokens).reshape(-1).shape[0])})"
        )
    return out


def _downsample_series_by_run(
    series: np.ndarray,
    run_index: list[dict[str, int | str]],
    stride: int,
) -> tuple[np.ndarray, list[dict[str, int | str]]]:
    stride = int(stride)
    if stride <= 1:
        return np.asarray(series, dtype=np.float32).reshape(-1), run_index

    ds = np.asarray(series, dtype=np.float32).reshape(-1)
    parts: list[np.ndarray] = []
    new_index: list[dict[str, int | str]] = []
    cursor = 0
    for item in run_index:
        length = int(item["length"])
        run_signal = ds[cursor : cursor + length]
        cursor += length
        run_downsampled = run_signal[::stride]
        updated = dict(item)
        updated["length"] = int(run_downsampled.shape[0])
        parts.append(run_downsampled)
        new_index.append(updated)

    if cursor != int(ds.shape[0]):
        raise ValueError(
            "Downsample mismatch across run boundaries "
            f"(consumed={cursor} total={int(ds.shape[0])})"
        )

    merged = (
        np.concatenate(parts).astype(np.float32, copy=False)
        if parts
        else np.empty((0,), dtype=np.float32)
    )
    return merged, new_index


def _broken_bar_count(fault_class: str) -> int:
    if fault_class == "healthy":
        return 0
    try:
        return int(str(fault_class).replace("b", ""))
    except Exception:
        return -1


def _eval_token_sequence(
    tokens: np.ndarray,
    model,
    max_sequence_length: int,
    window_prefix: int,
    batch_sz: int = 1024,
) -> np.ndarray:
    seq = np.asarray(tokens, dtype=np.int32).reshape(-1)
    if seq.shape[0] == 0:
        return np.asarray([], dtype=np.float32)
    prefix_len = min(int(window_prefix), int(seq.shape[0]))
    if seq.shape[0] <= max_sequence_length:
        return np.asarray([0.0] * prefix_len, dtype=np.float32)

    last_start = int(seq.shape[0] - max_sequence_length)
    prompts = np.zeros((batch_sz, max_sequence_length), dtype=np.int32)
    expected = np.zeros((batch_sz,), dtype=np.int32)
    scores: list[float] = []
    for i_start in range(0, last_start, batch_sz):
        i_end = min(i_start + batch_sz, last_start)
        b_sz = i_end - i_start
        for j, i in enumerate(range(i_start, i_end)):
            prompts[j, :] = seq[i : i + max_sequence_length]
            expected[j] = seq[i + max_sequence_length]
        probs = model(prompts[:b_sz], training=False)
        probs = np.asarray(probs, dtype=np.float32)
        pred = np.argmax(probs, axis=-1)
        nll = -np.log(probs[np.arange(b_sz), expected[:b_sz]])
        nll[pred == expected[:b_sz]] = 0.0
        scores.extend(float(v) for v in nll)
    return np.asarray([0.0] * prefix_len + scores, dtype=np.float32)


def _plot_run_scores(
    dst: Path,
    scores: np.ndarray,
    sliding_average_scores: np.ndarray,
    sliding_window_size: int,
    threshold: float,
    model_name: str,
    load_key: str,
    fault_class: str,
    channel: str,
    hop_seconds: float,
) -> None:
    bars = _broken_bar_count(fault_class)
    bars_label = "healthy" if bars == 0 else f"{bars} broken bars"
    time_axis_s = np.arange(np.asarray(scores).shape[0], dtype=np.float32) * float(
        hop_seconds
    )
    plt.figure(figsize=(14, 4))
    plt.plot(time_axis_s, scores, label="anomaly_score", linewidth=1.2)
    # if np.any(np.isfinite(sliding_average_scores)):
    #     plt.plot(
    #         time_axis_s,
    #         np.asarray(sliding_average_scores, dtype=np.float32),
    #         label=f"sliding_avg_{int(sliding_window_size)}",
    #         linewidth=1.4,
    #     )
    plt.axhline(
        threshold,
        color="tab:red",
        linestyle="--",
        linewidth=1.0,
        label="threshold",
    )
    plt.legend(
        title=(
            f"model={model_name} | load={load_key} | fault={bars_label} | signal={channel}"
        ),
        loc="upper right",
        fontsize=8,
        title_fontsize=9,
    )
    plt.xlabel("time (s)")
    plt.ylabel("score")
    plt.xlim(left=0.0)
    plt.tight_layout()
    dst.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(dst, dpi=160)
    plt.close()


def _split_series_by_run(
    series: np.ndarray,
    run_index: list[dict[str, int | str]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    cursor = 0
    arr = np.asarray(series, dtype=np.float32).reshape(-1)
    for item in run_index:
        length = int(item["length"])
        out.append(
            {
                "meta": item,
                "signal": np.asarray(arr[cursor : cursor + length], dtype=np.float32),
            }
        )
        cursor += length
    return out


def _plot_dataset_run_signal(
    dst: Path,
    signal: np.ndarray,
    model_name: str,
    load_key: str,
    fault_class: str,
    channel: str,
    run_id: int,
    split_name: str,
) -> None:
    bars = _broken_bar_count(fault_class)
    bars_label = "healthy" if bars == 0 else f"{bars} broken bars"
    plt.figure(figsize=(14, 3.5))
    plt.plot(np.asarray(signal, dtype=np.float32), linewidth=0.8)
    plt.legend(
        [split_name],
        title=(
            f"model={model_name} | load={load_key} | fault={bars_label} | signal={channel} | run={run_id:02d}"
        ),
        loc="upper right",
        fontsize=8,
        title_fontsize=9,
    )
    plt.xlabel("sample")
    plt.ylabel("value")
    plt.tight_layout()
    dst.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(dst, dpi=150)
    plt.close()


def _plot_dataset_run_signal_zoom(
    dst: Path,
    signal: np.ndarray,
    model_name: str,
    load_key: str,
    fault_class: str,
    channel: str,
    run_id: int,
    split_name: str,
    zoom_samples: int = 10000,
) -> None:
    start = np.random.default_rng().random() * max(
        0, signal.shape[0] - int(zoom_samples)
    )
    bars = _broken_bar_count(fault_class)
    bars_label = "healthy" if bars == 0 else f"{bars} broken bars"
    z = int(max(1, zoom_samples))
    zoom = np.asarray(signal[int(start) : int(start) + z], dtype=np.float32)
    plt.figure(figsize=(14, 3.5))
    plt.plot(zoom, linewidth=0.8)
    plt.legend(
        [f"{split_name} zoom_first_{z}"],
        title=(
            f"model={model_name} | load={load_key} | fault={bars_label} | signal={channel} | run={run_id:02d}"
        ),
        loc="upper right",
        fontsize=8,
        title_fontsize=9,
    )
    plt.xlabel("sample")
    plt.ylabel("value")
    plt.tight_layout()
    dst.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(dst, dpi=150)
    plt.close()


def _save_dataset_diagnostic_plots(
    data_dir: Path,
    model_name: str,
    channel: str,
    train_series: np.ndarray,
    train_run_index: list[dict[str, int | str]],
    val_series: np.ndarray,
    val_run_index: list[dict[str, int | str]],
    broken_series: np.ndarray,
    broken_run_index: list[dict[str, int | str]],
    zoom_samples: int = 10000,
) -> None:
    plot_dir = data_dir / "dataset_plots"
    scenario_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    ordered_sources: list[tuple[str, list[dict[str, Any]]]] = [
        ("val_healthy", _split_series_by_run(val_series, val_run_index)),
        ("broken", _split_series_by_run(broken_series, broken_run_index)),
        ("train_healthy", _split_series_by_run(train_series, train_run_index)),
    ]

    for split_name, entries in ordered_sources:
        for rec in entries:
            meta = cast(dict[str, Any], rec["meta"])
            key = (
                str(meta["channel"]),
                str(meta["load_key"]),
                str(meta["fault_class"]),
            )
            if key in scenario_map:
                continue
            scenario_map[key] = {
                "split": split_name,
                "meta": meta,
                "signal": np.asarray(rec["signal"], dtype=np.float32),
            }

    for rec in scenario_map.values():
        meta = cast(dict[str, Any], rec["meta"])
        split_name = str(rec["split"])
        signal = np.asarray(rec["signal"], dtype=np.float32)
        run_id = int(meta["run_id"])
        load_key = str(meta["load_key"])
        fault_class = str(meta["fault_class"])
        bars = _broken_bar_count(fault_class)
        bars_label = "healthy" if bars == 0 else f"{bars}b"
        file_stem = f"{split_name}_{channel}_{load_key}_{bars_label}_run{run_id:02d}"
        _plot_dataset_run_signal(
            dst=plot_dir / f"{file_stem}.png",
            signal=signal,
            model_name=model_name,
            load_key=load_key,
            fault_class=fault_class,
            channel=channel,
            run_id=run_id,
            split_name=split_name,
        )
        _plot_dataset_run_signal_zoom(
            dst=plot_dir / f"{file_stem}_zoom.png",
            signal=signal,
            model_name=model_name,
            load_key=load_key,
            fault_class=fault_class,
            channel=channel,
            run_id=run_id,
            split_name=split_name,
            zoom_samples=zoom_samples,
        )


def _collect_mapped_windows(
    signal: np.ndarray,
    mapper: str,
    window_size: int,
    stride: int,
    mapper_params: dict[str, Any],
    max_windows: int,
) -> np.ndarray:
    if int(max_windows) <= 0:
        return np.empty((0,), dtype=np.float32)

    rng = np.random.default_rng()
    windows: list[np.ndarray] = []
    seen = 0
    for w in iter_windows_for_segments(
        ds=np.asarray(signal, dtype=np.float32).reshape(-1),
        segment_lengths=[int(np.asarray(signal).shape[0])],
        stride=int(stride),
        mapper=cast(Any, mapper),
        window_size=int(window_size),
        **mapper_params,
    ):
        win = np.asarray(w, dtype=np.float32)
        if seen < int(max_windows):
            windows.append(win)
        else:
            j = int(rng.integers(0, seen + 1))
            if j < int(max_windows):
                windows[j] = win
        seen += 1
    if not windows:
        return np.empty((0,), dtype=np.float32)
    if len(windows) > 1:
        rng.shuffle(windows)
    return np.stack(windows, axis=0)


def _mapped_window_to_plot_image(window: np.ndarray, mapper: str) -> np.ndarray:
    arr = np.asarray(window, dtype=np.float32)
    if arr.ndim == 1:
        side = int(round(np.sqrt(float(arr.size))))
        if side > 1 and side * side == int(arr.size):
            arr = arr.reshape(side, side)
        else:
            arr = arr.reshape(1, -1)
    elif arr.ndim > 2:
        arr = arr.reshape(arr.shape[0], -1)

    # Internal mapped windows for image mappers are (time_slices, bins/freq).
    # For imshow, x is columns and y is rows; transpose so x=time and y=bin/freq.
    if mapper in {"cdf_image", "spectrogram", "spectogram"} and arr.ndim == 2:
        arr = arr.T
    return np.asarray(arr, dtype=np.float32)


def _plot_tokenizer_reconstruction(
    dst: Path,
    windows: np.ndarray,
    reconstruction: np.ndarray,
    mapper: str,
    model_name: str,
    load_key: str,
    fault_class: str,
    channel: str,
    run_id: int,
) -> None:
    n = min(int(windows.shape[0]), int(reconstruction.shape[0]))
    if n <= 0:
        return
    bars = _broken_bar_count(fault_class)
    bars_label = "healthy" if bars == 0 else f"{bars} broken bars"

    if mapper in {"cdf_image", "spectrogram", "spectogram"}:
        n = min(8, n)
        src_imgs = [
            _mapped_window_to_plot_image(
                np.asarray(windows[i], dtype=np.float32), mapper
            )
            for i in range(n)
        ]
        rec_imgs = [
            _mapped_window_to_plot_image(
                np.asarray(reconstruction[i], dtype=np.float32), mapper
            )
            for i in range(n)
        ]
        vmin = float(
            min(
                min(float(np.min(img)) for img in src_imgs),
                min(float(np.min(img)) for img in rec_imgs),
            )
        )
        vmax = float(
            max(
                max(float(np.max(img)) for img in src_imgs),
                max(float(np.max(img)) for img in rec_imgs),
            )
        )
        if vmax <= vmin:
            vmax = vmin + 1e-6

        fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 5.0), squeeze=False)
        cbar_mappable = None
        for i in range(n):
            ax_src = axes[0, i]
            ax_rec = axes[1, i]
            im0 = ax_src.imshow(
                src_imgs[i],
                cmap="viridis",
                aspect="auto",
                interpolation="nearest",
                origin="lower",
                vmin=vmin,
                vmax=vmax,
            )
            ax_rec.imshow(
                rec_imgs[i],
                cmap="viridis",
                aspect="auto",
                interpolation="nearest",
                origin="lower",
                vmin=vmin,
                vmax=vmax,
            )
            cbar_mappable = im0
            ax_src.set_title(f"window {i + 1}", fontsize=9)
            ax_src.set_xticks([])
            ax_src.set_yticks([])
            ax_rec.set_xticks([])
            ax_rec.set_yticks([])

        axes[0, 0].set_ylabel("mapped", fontsize=9)
        axes[1, 0].set_ylabel("recon", fontsize=9)
        fig.suptitle(
            (
                f"model={model_name} | load={load_key} | fault={bars_label} "
                f"| signal={channel} | run={run_id:02d}"
            ),
            fontsize=10,
        )
        if cbar_mappable is not None:
            fig.colorbar(cbar_mappable, ax=axes, fraction=0.02, pad=0.01)
        fig.tight_layout()
        dst.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dst, dpi=150)
        plt.close(fig)
        return

    n = min(6, n)
    fig, axes = plt.subplots(n, 1, figsize=(14, 2.8 * n), squeeze=False)
    for i in range(n):
        ax = axes[i, 0]
        src = np.asarray(windows[i], dtype=np.float32).reshape(-1)
        rec = np.asarray(reconstruction[i], dtype=np.float32).reshape(-1)
        ax.plot(src, label="mapped_window", linewidth=1.0)
        ax.plot(rec, label="reconstruction", linewidth=1.0, alpha=0.9)
        ax.set_xlabel("feature index")
        ax.set_ylabel("value")
        if i == 0:
            ax.legend(fontsize=8)
    fig.suptitle(
        f"model={model_name} | load={load_key} | fault={bars_label} | signal={channel} | run={run_id:02d}",
        fontsize=10,
    )
    fig.tight_layout()
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst, dpi=150)
    plt.close(fig)


def _plot_pretrain_windows_for_run(
    dst: Path,
    windows: np.ndarray,
    mapper: str,
    model_name: str,
    load_key: str,
    fault_class: str,
    channel: str,
    run_id: int,
) -> None:
    n = min(6, int(windows.shape[0]))
    if n <= 0:
        return

    bars = _broken_bar_count(fault_class)
    bars_label = "healthy" if bars == 0 else f"{bars} broken bars"

    if mapper in {"cdf_image", "spectrogram", "spectogram"}:
        fig, axes = plt.subplots(2, 3, figsize=(11, 6), squeeze=False)
        vmin = float(np.min(windows[:n]))
        vmax = float(np.max(windows[:n]))
        if vmax <= vmin:
            vmax = vmin + 1e-6
        cbar_mappable = None
        for i in range(6):
            ax = axes[i // 3, i % 3]
            if i < n:
                img = _mapped_window_to_plot_image(
                    np.asarray(windows[i], dtype=np.float32), mapper
                )
                im = ax.imshow(
                    img,
                    cmap="viridis",
                    aspect="auto",
                    interpolation="nearest",
                    origin="lower",
                    vmin=vmin,
                    vmax=vmax,
                )
                cbar_mappable = im
                ax.set_title(f"window {i + 1}", fontsize=8)
            else:
                ax.axis("off")
            ax.set_xticks([])
            ax.set_yticks([])

        fig.suptitle(
            (
                f"pretrain mapped windows | model={model_name} | load={load_key} "
                f"| fault={bars_label} | signal={channel} | run={run_id:02d}"
            ),
            fontsize=9,
        )
        if cbar_mappable is not None:
            fig.colorbar(cbar_mappable, ax=axes, fraction=0.02, pad=0.01)
        fig.tight_layout()
        dst.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(dst, dpi=150)
        plt.close(fig)
        return

    fig, axes = plt.subplots(2, 3, figsize=(12, 6), squeeze=False)
    for i in range(6):
        ax = axes[i // 3, i % 3]
        if i < n:
            sig = np.asarray(windows[i], dtype=np.float32).reshape(-1)
            ax.plot(sig, linewidth=1.0)
            ax.set_title(f"window {i + 1}", fontsize=8)
        else:
            ax.axis("off")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        (
            f"pretrain mapped windows | model={model_name} | load={load_key} "
            f"| fault={bars_label} | signal={channel} | run={run_id:02d}"
        ),
        fontsize=9,
    )
    fig.tight_layout()
    dst.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dst, dpi=150)
    plt.close(fig)


def _save_pretrain_window_plots(
    data_dir: Path,
    model_name: str,
    channel: str,
    mapper: str,
    window_size: int,
    stride: int,
    mapper_params: dict[str, Any],
    series: np.ndarray,
    run_index: list[dict[str, int | str]],
    max_runs: int = 4,
) -> None:
    plot_dir = data_dir / "pretrain_window_plots"
    entries = _split_series_by_run(series, run_index)
    if not entries:
        return

    selected: list[dict[str, Any]] = []
    used_loads: set[str] = set()
    for rec in entries:
        load_key = str(cast(dict[str, Any], rec["meta"])["load_key"])
        if load_key in used_loads:
            continue
        selected.append(rec)
        used_loads.add(load_key)
        if len(selected) >= int(max_runs):
            break
    if len(selected) < int(max_runs):
        for rec in entries:
            if rec in selected:
                continue
            selected.append(rec)
            if len(selected) >= int(max_runs):
                break

    for rec in selected:
        meta = cast(dict[str, Any], rec["meta"])
        signal = np.asarray(rec["signal"], dtype=np.float32)
        windows = _collect_mapped_windows(
            signal=signal,
            mapper=mapper,
            window_size=window_size,
            stride=stride,
            mapper_params=mapper_params,
            max_windows=6,
        )
        if windows.size == 0:
            continue
        run_id = int(meta["run_id"])
        load_key = str(meta["load_key"])
        fault_class = str(meta["fault_class"])
        bars = _broken_bar_count(fault_class)
        bars_label = "healthy" if bars == 0 else f"{bars}b"
        file_stem = f"pretrain_{channel}_{load_key}_{bars_label}_run{run_id:02d}"
        _plot_pretrain_windows_for_run(
            dst=plot_dir / f"{file_stem}.png",
            windows=windows,
            mapper=mapper,
            model_name=model_name,
            load_key=load_key,
            fault_class=fault_class,
            channel=channel,
            run_id=run_id,
        )


def _write_sampling_rate_report(
    adapter: MatlabMotorDatasetAdapter,
    data_dir: Path,
    sampling_profile: dict[str, float | int | str],
    dataset_options,
) -> None:
    sampling_rate_hz = float(sampling_profile["sampling_rate_hz"])
    run_duration = float(sampling_profile["run_duration"])
    post_cutoff_duration = float(sampling_profile["post_cutoff_duration"])
    trim_start_samples = int(sampling_profile["trim_start_samples"])
    raw_points = int(sampling_profile["raw_points_per_run"])
    post_cutoff_points = int(sampling_profile["post_cutoff_points_per_run"])

    channels = list(adapter.monitored_channels)
    reference_fault_class = str(sampling_profile["fault_class"])
    reference_load_key = str(sampling_profile["load_key"])
    reference_run_id = int(sampling_profile["run_id"])
    selected_channel = str(sampling_profile["channel"])

    per_signal: dict[str, dict[str, float | int]] = {}
    for ch in channels:
        sid = adapter.make_sample_id(
            fault_class=reference_fault_class,
            load_key=reference_load_key,
            run_id=reference_run_id,
            channel=ch,
        )
        raw_signal = adapter.load_signal(
            sample_id=sid,
            normalize=False,
            decimation_factor=1,
            trim_start_samples=0,
        )
        raw_len = int(np.asarray(raw_signal, dtype=np.float32).shape[0])
        ch_sampling_rate_hz = float(raw_len) / float(run_duration)
        ch_post_cutoff_points = max(0, int(raw_len - trim_start_samples))
        ch_decimation_factor = int(
            _resolve_channel_decimation_factor(
                dataset_options=dataset_options, channel=ch
            )
        )
        ch_effective_sampling_rate_hz = float(ch_sampling_rate_hz) / float(
            ch_decimation_factor
        )
        per_signal[ch] = {
            "raw_points_per_run": int(raw_len),
            "sampling_rate_hz": float(ch_sampling_rate_hz),
            "post_cutoff_points_per_run": int(ch_post_cutoff_points),
            "decimation_factor": int(ch_decimation_factor),
            "effective_sampling_rate_hz": float(ch_effective_sampling_rate_hz),
        }

    selected_signal_report = per_signal.get(selected_channel, None)
    selected_decimation_factor = (
        int(selected_signal_report["decimation_factor"])
        if selected_signal_report is not None
        else int(_resolve_channel_decimation_factor(dataset_options, selected_channel))
    )
    report = {
        "note": (
            "Sampling rates are derived per monitored channel from the MATLAB source. "
            "Currents/voltages and vibration channels may differ; windowing should use the selected channel's effective_sampling_rate_hz."
        ),
        "run_duration_s": run_duration,
        "startup_trim_samples": trim_start_samples,
        "post_cutoff_duration_s": post_cutoff_duration,
        "raw_points_per_run": raw_points,
        "post_cutoff_points_per_run": post_cutoff_points,
        "sampling_rate_hz": sampling_rate_hz,
        "decimation_factor": int(selected_decimation_factor),
        "effective_sampling_rate_hz": float(
            sampling_rate_hz / selected_decimation_factor
        ),
        "reference": {
            "fault_class": str(reference_fault_class),
            "load_key": str(reference_load_key),
            "run_id": int(reference_run_id),
            "channel": str(selected_channel),
        },
        "per_signal": per_signal,
    }
    (data_dir / "sampling_rate_by_signal.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )


def _derive_sampling_profile(
    adapter: MatlabMotorDatasetAdapter,
    fault_class: str,
    channel: str,
    load_key: str,
    run_id: int,
    run_duration: float,
    trim_start_samples: int,
) -> dict[str, float | int | str]:
    run_duration_s = float(run_duration)
    if run_duration_s <= 0.0:
        raise ValueError("dataset.run_duration must be > 0")

    trim_n = int(trim_start_samples)
    if trim_n < 0:
        raise ValueError("dataset.startup_trim_samples must be >= 0")

    sample_id = adapter.make_sample_id(
        fault_class=fault_class,
        load_key=load_key,
        run_id=int(run_id),
        channel=channel,
    )
    raw_signal = adapter.load_signal(
        sample_id=sample_id,
        normalize=False,
        decimation_factor=1,
        trim_start_samples=0,
    )
    raw_points = int(np.asarray(raw_signal).shape[0])
    if raw_points <= 0:
        raise ValueError("Cannot infer sampling rate from an empty run")
    if trim_n >= raw_points:
        raise ValueError(
            "dataset.startup_trim_samples must be smaller than run length "
            f"({trim_n} >= {raw_points})"
        )

    sampling_rate_hz = float(raw_points) / run_duration_s
    post_cutoff_points = int(raw_points - trim_n)
    post_cutoff_duration_s = float(post_cutoff_points) / sampling_rate_hz

    return {
        "fault_class": str(fault_class),
        "channel": str(channel),
        "load_key": str(load_key),
        "run_id": int(run_id),
        "run_duration": run_duration_s,
        "trim_start_samples": trim_n,
        "raw_points_per_run": raw_points,
        "post_cutoff_points_per_run": post_cutoff_points,
        "sampling_rate_hz": sampling_rate_hz,
        "post_cutoff_duration": post_cutoff_duration_s,
    }


def _save_tokenizer_reconstruction_plots(
    data_dir: Path,
    model,
    tokenizer_id: str,
    mapper: str,
    window_size: int,
    stride: int,
    mapper_params: dict[str, Any],
    model_name: str,
    channel: str,
    val_series: np.ndarray,
    val_run_index: list[dict[str, int | str]],
    broken_series: np.ndarray,
    broken_run_index: list[dict[str, int | str]],
) -> None:
    if model is None or tokenizer_id in {"trivial", "bucket", "sax"}:
        return

    plot_dir = data_dir / "reconstruction_plots"
    scenario_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    ordered_sources: list[tuple[str, list[dict[str, Any]]]] = [
        ("val_healthy", _split_series_by_run(val_series, val_run_index)),
        ("broken", _split_series_by_run(broken_series, broken_run_index)),
    ]
    for _split_name, entries in ordered_sources:
        for rec in entries:
            meta = cast(dict[str, Any], rec["meta"])
            key = (
                str(meta["channel"]),
                str(meta["load_key"]),
                str(meta["fault_class"]),
            )
            if key in scenario_map:
                continue
            scenario_map[key] = rec

    for rec in scenario_map.values():
        meta = cast(dict[str, Any], rec["meta"])
        signal = np.asarray(rec["signal"], dtype=np.float32)
        windows = _collect_mapped_windows(
            signal=signal,
            mapper=mapper,
            window_size=window_size,
            stride=stride,
            mapper_params=mapper_params,
            max_windows=8,
        )
        if windows.size == 0:
            continue
        outputs = model.predict(windows, verbose=0)
        if not isinstance(outputs, (list, tuple)) or len(outputs) == 0:
            continue
        reconstruction = np.asarray(outputs[0], dtype=np.float32)
        run_id = int(meta["run_id"])
        load_key = str(meta["load_key"])
        fault_class = str(meta["fault_class"])
        bars = _broken_bar_count(fault_class)
        bars_label = "healthy" if bars == 0 else f"{bars}b"
        file_stem = f"recon_{channel}_{load_key}_{bars_label}_run{run_id:02d}"
        _plot_tokenizer_reconstruction(
            dst=plot_dir / f"{file_stem}.png",
            windows=windows,
            reconstruction=reconstruction,
            mapper=str(mapper),
            model_name=model_name,
            load_key=load_key,
            fault_class=fault_class,
            channel=channel,
            run_id=run_id,
        )


def _resolve_motor_windowing(
    mapper: str,
    mapper_params: dict[str, Any],
    sample_rate_hz: float,
    decimation_factor: int,
    lowpass_cutoff_hz: float | None,
    window_duration_ms: float,
    hop_ms: float,
    timeslices: int,
) -> dict[str, Any]:
    if sample_rate_hz <= 0:
        raise ValueError("sampling rate must be > 0")
    if decimation_factor <= 0:
        raise ValueError("decimation_factor must be > 0")
    if window_duration_ms <= 0.0:
        raise ValueError("dataset.window_duration_ms must be > 0")
    if hop_ms <= 0.0:
        raise ValueError("dataset.hop_ms must be > 0")
    if timeslices <= 0:
        raise ValueError("dataset.timeslices must be > 0")

    post_decimation_points_per_second = float(sample_rate_hz) / float(decimation_factor)
    target_window_samples = max(
        1.0,
        (float(window_duration_ms) / 1000.0) * post_decimation_points_per_second,
    )
    samples_per_timeslice = max(
        1, int(round(target_window_samples / float(timeslices)))
    )
    window_size = int(samples_per_timeslice * int(timeslices))

    target_hop_samples = max(
        1.0,
        (float(hop_ms) / 1000.0) * post_decimation_points_per_second,
    )
    stride = max(1, int(round(target_hop_samples)))

    actual_window_duration_ms = (
        float(window_size) / post_decimation_points_per_second * 1000.0
    )
    actual_hop_ms = float(stride) / post_decimation_points_per_second * 1000.0

    resolved_mapper_params = dict(mapper_params)
    if mapper in {"mean_std", "cdf_image", "spectrogram"}:
        resolved_mapper_params["points_per_cell"] = int(samples_per_timeslice)
    if mapper in {"cdf_image", "spectrogram"}:
        resolved_mapper_params["num_bins"] = int(timeslices)
    if mapper in {"spectrogram"}:
        max_freq_hz = float(
            resolved_mapper_params.get(
                "max_freq_hz",
                lowpass_cutoff_hz if lowpass_cutoff_hz is not None else 400.0,
            )
        )
        if max_freq_hz <= 0.0:
            raise ValueError("spectrogram max_freq_hz must be > 0")

        freq_scale = (
            str(resolved_mapper_params.get("freq_scale", "linear")).strip().lower()
        )
        num_bins_total = int(resolved_mapper_params["num_bins"])
        piecewise_high_bins = int(resolved_mapper_params.get("piecewise_high_bins", 0))
        if freq_scale == "piecewise":
            # Optional override: if piecewise_split_hz is set in mapper_params, use it.
            # Otherwise fall back to dataset low-pass cutoff (if provided), then max_freq_hz.
            split_override_raw = resolved_mapper_params.get("piecewise_split_hz", None)
            if split_override_raw is not None:
                piecewise_split_hz = float(split_override_raw)
            elif lowpass_cutoff_hz is not None:
                piecewise_split_hz = float(lowpass_cutoff_hz)
            else:
                piecewise_split_hz = float(max_freq_hz)
            if piecewise_split_hz <= 0.0:
                raise ValueError("spectrogram piecewise_split_hz must be > 0")
            if piecewise_high_bins < 0 or piecewise_high_bins >= num_bins_total:
                raise ValueError(
                    "spectrogram piecewise_high_bins must satisfy "
                    f"0 <= piecewise_high_bins < num_bins (got {piecewise_high_bins} vs {num_bins_total})"
                )

            piecewise_low_hz = float(
                resolved_mapper_params.get("piecewise_low_hz", 0.0)
            )
            if piecewise_low_hz < 0.0:
                raise ValueError("spectrogram piecewise_low_hz must be >= 0")
            if piecewise_low_hz >= piecewise_split_hz:
                raise ValueError(
                    "spectrogram piecewise_low_hz must be < piecewise_split_hz "
                    f"(got {piecewise_low_hz} vs {piecewise_split_hz})"
                )

            low_bins = max(num_bins_total - piecewise_high_bins, 1)
            target_band_hz = float(piecewise_split_hz - piecewise_low_hz)
            resolved_mapper_params["piecewise_low_hz"] = float(piecewise_low_hz)
            resolved_mapper_params["piecewise_split_hz"] = float(piecewise_split_hz)
            resolved_mapper_params["piecewise_high_bins"] = int(piecewise_high_bins)
            resolved_mapper_params["freq_pooling"] = str(
                resolved_mapper_params.get("freq_pooling", "mean")
            )
        else:
            low_bins = max(num_bins_total, 1)
            target_band_hz = float(max_freq_hz)

        resolved_mapper_params["freq_scale"] = str(freq_scale)
        resolved_mapper_params["sample_rate_hz"] = float(
            post_decimation_points_per_second
        )

        # Choose nfft so bins 0..(num_bins-1) cover approximately 0..max_freq_hz.
        # With rFFT bins: f[q] = q * fs / nfft, so set nfft ~= fs*(num_bins-1)/max_freq_hz.
        required_nfft_for_band = int(
            np.ceil(
                post_decimation_points_per_second
                * max(int(low_bins) - 1, 1)
                / max(target_band_hz, 1e-6)
            )
        )
        configured_nfft = int(resolved_mapper_params.get("nfft", 0))
        resolved_mapper_params["noverlap"] = int(
            resolved_mapper_params.get("noverlap", 0)
        )
        resolved_mapper_params["nfft"] = int(
            max(
                configured_nfft,
                int(resolved_mapper_params["points_per_cell"]),
                2 * (int(resolved_mapper_params["num_bins"]) - 1),
                required_nfft_for_band,
            )
        )
        resolved_mapper_params["max_freq_hz"] = float(max_freq_hz)
        # Spectrogram windows must be comparable across runs/splits; use relative dB.
        resolved_mapper_params["db_scale"] = True
        resolved_mapper_params["db_floor_db"] = float(
            resolved_mapper_params.get("db_floor_db", -80.0)
        )
        resolved_mapper_params["log_scale"] = False
        resolved_mapper_params["normalize"] = False
    if mapper == "cdf_image":
        resolved_mapper_params.pop("bin_edges", None)

    return {
        "window_size": int(window_size),
        "stride": int(stride),
        "samples_per_timeslice": int(samples_per_timeslice),
        "actual_window_duration_ms": float(actual_window_duration_ms),
        "actual_hop_ms": float(actual_hop_ms),
        "timeslices": int(timeslices),
        "resolved_mapper_params": resolved_mapper_params,
    }


def _log_tf_runtime_diagnostics(diagnostics_path: Path) -> None:
    try:
        import tensorflow as tf

        build_info = tf.sysconfig.get_build_info()
        physical = tf.config.list_physical_devices("GPU")
        logical = tf.config.list_logical_devices("GPU")
        append_jsonl(
            diagnostics_path,
            "tf_runtime",
            pid=int(os.getpid()),
            cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            tf_version=tf.__version__,
            cuda_build_version=build_info.get("cuda_version"),
            cudnn_build_version=build_info.get("cudnn_version"),
            is_cuda_build=bool(tf.test.is_built_with_cuda()),
            physical_gpu_count=len(physical),
            logical_gpu_count=len(logical),
            physical_gpu_devices=[d.name for d in physical],
            logical_gpu_devices=[d.name for d in logical],
        )
    except Exception as exc:
        append_jsonl(
            diagnostics_path,
            "tf_runtime_error",
            error=type(exc).__name__,
            details=str(exc),
        )


def _train_one_with_options(
    config_path: Path,
    options,
    retrain_models: bool,
    prepare_cache_only: bool,
    eval_only: bool,
    force_reeval: bool,
) -> None:
    if eval_only and prepare_cache_only:
        raise ValueError("--eval-only cannot be combined with --prepare-cache-only")

    vq = options.vqvae_options

    state_dir = options.data_dir / "state"
    state_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_path = state_dir / "diagnostics.jsonl"
    append_jsonl(
        diagnostics_path,
        "motor_train_start",
        config_path=str(config_path),
        tokenizer=vq.tokenizer,
    )
    print(
        "[phase] starting experiment "
        f"{options.name} tokenizer={vq.tokenizer} mapper={vq.window_mapper}"
    )
    _log_tf_runtime_diagnostics(diagnostics_path)

    adapter = MatlabMotorDatasetAdapter(
        spec_path=Path(options.dataset.spec_path),
        selected_channels=[options.dataset.channel],
    )

    selected_loads = _select_loads(adapter.load_keys, options.dataset.load_keys)
    selected_runs = _select_runs(adapter.run_count, options.dataset.run_ids)
    healthy_run_splits = _split_healthy_runs_for_motor_anomaly(
        run_ids=selected_runs,
        seed=int(options.dataset.split_seed),
        tokenizer_run_count=int(options.dataset.tokenizer_run_count),
        transformer_train_run_count=int(options.dataset.transformer_train_run_count),
        transformer_val_run_count=int(options.dataset.transformer_val_run_count),
        healthy_test_run_count=int(options.dataset.healthy_test_run_count),
    )
    tokenizer_runs = list(healthy_run_splits["tokenizer_runs"])
    transformer_train_runs = list(healthy_run_splits["transformer_train_runs"])
    transformer_val_runs = list(healthy_run_splits["transformer_val_runs"])
    healthy_test_runs = list(healthy_run_splits["healthy_test_runs"])
    anomaly_fault_classes = [
        str(fc)
        for fc in (options.dataset.anomaly_fault_classes or ["1b", "2b", "3b", "4b"])
    ]
    anomaly_fault_classes = [fc for fc in anomaly_fault_classes if fc != "healthy"]
    if not anomaly_fault_classes:
        raise ValueError(
            "dataset.anomaly_fault_classes must contain at least one broken class"
        )

    print(
        "[phase] starting dataset build "
        f"signal={options.dataset.channel} fault_class={options.dataset.fault_class} "
        f"loads={len(selected_loads)} runs={len(selected_runs)}"
    )
    print(
        "[phase] split healthy runs "
        f"tokenizer={tokenizer_runs} "
        f"transformer_train={transformer_train_runs} "
        f"transformer_val={transformer_val_runs} "
        f"healthy_test={healthy_test_runs}"
    )

    build_series_t0 = time.perf_counter()
    decimation_factor = _resolve_channel_decimation_factor(
        dataset_options=options.dataset,
        channel=str(options.dataset.channel),
    )
    trim_start_samples = int(options.dataset.startup_trim_samples)
    run_duration = float(options.dataset.run_duration)

    sampling_profile = _derive_sampling_profile(
        adapter=adapter,
        fault_class=str(options.dataset.fault_class),
        channel=str(options.dataset.channel),
        load_key=str(selected_loads[0]),
        run_id=int(selected_runs[0]),
        run_duration=run_duration,
        trim_start_samples=trim_start_samples,
    )
    sampling_rate_hz = float(sampling_profile["sampling_rate_hz"])
    lowpass_cutoff_hz = (
        float(options.dataset.lowpass_cutoff_hz)
        if getattr(options.dataset, "lowpass_cutoff_hz", None) is not None
        else None
    )
    if lowpass_cutoff_hz is not None and lowpass_cutoff_hz <= 0.0:
        raise ValueError("dataset.lowpass_cutoff_hz must be > 0 when provided")

    _write_sampling_rate_report(
        adapter=adapter,
        data_dir=options.data_dir,
        sampling_profile=sampling_profile,
        dataset_options=options.dataset,
    )

    normalization_min: float | None = None
    normalization_max: float | None = None
    if bool(options.dataset.normalize):
        normalization_train_runs = sorted(set(tokenizer_runs + transformer_train_runs))
        normalization_min, normalization_max = _fit_signal_minmax_on_train_runs(
            adapter=adapter,
            fault_class=str(options.dataset.fault_class),
            channel=str(options.dataset.channel),
            load_keys=selected_loads,
            run_ids=normalization_train_runs,
            decimation_factor=decimation_factor,
            trim_start_samples=trim_start_samples,
            diagnostics_path=diagnostics_path,
            lowpass_cutoff_hz=lowpass_cutoff_hz,
            sample_rate_hz=sampling_rate_hz,
        )

    tokenizer_series, tokenizer_run_index = _build_training_series(
        adapter=adapter,
        fault_class=options.dataset.fault_class,
        channel=options.dataset.channel,
        load_keys=selected_loads,
        run_ids=tokenizer_runs,
        normalize=options.dataset.normalize,
        decimation_factor=decimation_factor,
        trim_start_samples=trim_start_samples,
        diagnostics_path=diagnostics_path,
        normalization_min=normalization_min,
        normalization_max=normalization_max,
        lowpass_cutoff_hz=lowpass_cutoff_hz,
        sample_rate_hz=sampling_rate_hz,
    )
    transformer_train_series, transformer_train_run_index = _build_training_series(
        adapter=adapter,
        fault_class=options.dataset.fault_class,
        channel=options.dataset.channel,
        load_keys=selected_loads,
        run_ids=transformer_train_runs,
        normalize=options.dataset.normalize,
        decimation_factor=decimation_factor,
        trim_start_samples=trim_start_samples,
        diagnostics_path=diagnostics_path,
        normalization_min=normalization_min,
        normalization_max=normalization_max,
        lowpass_cutoff_hz=lowpass_cutoff_hz,
        sample_rate_hz=sampling_rate_hz,
    )
    transformer_val_series, transformer_val_run_index = _build_training_series(
        adapter=adapter,
        fault_class=options.dataset.fault_class,
        channel=options.dataset.channel,
        load_keys=selected_loads,
        run_ids=transformer_val_runs,
        normalize=options.dataset.normalize,
        decimation_factor=decimation_factor,
        trim_start_samples=trim_start_samples,
        diagnostics_path=diagnostics_path,
        normalization_min=normalization_min,
        normalization_max=normalization_max,
        lowpass_cutoff_hz=lowpass_cutoff_hz,
        sample_rate_hz=sampling_rate_hz,
    )
    healthy_test_series, healthy_test_run_index = _build_training_series(
        adapter=adapter,
        fault_class=options.dataset.fault_class,
        channel=options.dataset.channel,
        load_keys=selected_loads,
        run_ids=healthy_test_runs,
        normalize=options.dataset.normalize,
        decimation_factor=decimation_factor,
        trim_start_samples=trim_start_samples,
        diagnostics_path=diagnostics_path,
        normalization_min=normalization_min,
        normalization_max=normalization_max,
        lowpass_cutoff_hz=lowpass_cutoff_hz,
        sample_rate_hz=sampling_rate_hz,
    )
    broken_series, broken_run_index = _build_multi_fault_series(
        adapter=adapter,
        fault_classes=anomaly_fault_classes,
        channel=options.dataset.channel,
        load_keys=selected_loads,
        run_ids=selected_runs,
        normalize=options.dataset.normalize,
        decimation_factor=decimation_factor,
        trim_start_samples=trim_start_samples,
        diagnostics_path=diagnostics_path,
        normalization_min=normalization_min,
        normalization_max=normalization_max,
        lowpass_cutoff_hz=lowpass_cutoff_hz,
        sample_rate_hz=sampling_rate_hz,
    )
    append_jsonl(
        diagnostics_path,
        "dataset_series_built",
        duration_s=time.perf_counter() - build_series_t0,
        selected_load_count=len(selected_loads),
        selected_run_count=len(selected_runs),
        lowpass_cutoff_hz=lowpass_cutoff_hz,
    )
    print(
        "[phase] finished dataset build "
        f"tokenizer_points={int(tokenizer_series.shape[0])} "
        f"transformer_train_points={int(transformer_train_series.shape[0])} "
        f"mapper={vq.window_mapper}"
    )

    save_series_t0 = time.perf_counter()
    np.save(options.extraction_dir / "tokenizer_train_series.npy", tokenizer_series)
    np.save(
        options.extraction_dir / "transformer_train_series.npy",
        transformer_train_series,
    )
    np.save(
        options.extraction_dir / "transformer_val_series.npy", transformer_val_series
    )
    np.save(options.extraction_dir / "healthy_test_series.npy", healthy_test_series)
    np.save(options.extraction_dir / "broken_series.npy", broken_series)
    (options.extraction_dir / "tokenizer_train_series_index.json").write_text(
        json.dumps(tokenizer_run_index, indent=2), encoding="utf-8"
    )
    (options.extraction_dir / "transformer_train_series_index.json").write_text(
        json.dumps(transformer_train_run_index, indent=2), encoding="utf-8"
    )
    (options.extraction_dir / "transformer_val_series_index.json").write_text(
        json.dumps(transformer_val_run_index, indent=2), encoding="utf-8"
    )
    (options.extraction_dir / "healthy_test_series_index.json").write_text(
        json.dumps(healthy_test_run_index, indent=2), encoding="utf-8"
    )
    (options.extraction_dir / "broken_series_index.json").write_text(
        json.dumps(broken_run_index, indent=2), encoding="utf-8"
    )
    append_jsonl(
        diagnostics_path,
        "dataset_series_saved",
        duration_s=time.perf_counter() - save_series_t0,
        tokenizer_train_series_path=str(
            options.extraction_dir / "tokenizer_train_series.npy"
        ),
        tokenizer_train_series_points=int(tokenizer_series.shape[0]),
        transformer_train_series_path=str(
            options.extraction_dir / "transformer_train_series.npy"
        ),
        transformer_train_series_points=int(transformer_train_series.shape[0]),
        transformer_val_series_path=str(
            options.extraction_dir / "transformer_val_series.npy"
        ),
        transformer_val_series_points=int(transformer_val_series.shape[0]),
        healthy_test_series_path=str(
            options.extraction_dir / "healthy_test_series.npy"
        ),
        healthy_test_series_points=int(healthy_test_series.shape[0]),
        broken_series_path=str(options.extraction_dir / "broken_series.npy"),
        broken_series_points=int(broken_series.shape[0]),
        tokenizer_train_series_mib=bytes_to_mib(int(tokenizer_series.nbytes)),
        transformer_train_series_mib=bytes_to_mib(int(transformer_train_series.nbytes)),
        transformer_val_series_mib=bytes_to_mib(int(transformer_val_series.nbytes)),
        healthy_test_series_mib=bytes_to_mib(int(healthy_test_series.nbytes)),
        broken_series_mib=bytes_to_mib(int(broken_series.nbytes)),
        run_index_path=str(
            options.extraction_dir / "tokenizer_train_series_index.json"
        ),
    )

    dataset_plot_t0 = time.perf_counter()
    # _save_dataset_diagnostic_plots(
    #     data_dir=options.data_dir,
    #     model_name=str(options.name),
    #     channel=str(options.dataset.channel),
    #     train_series=transformer_train_series,
    #     train_run_index=transformer_train_run_index,
    #     val_series=healthy_test_series,
    #     val_run_index=healthy_test_run_index,
    #     broken_series=broken_series,
    #     broken_run_index=broken_run_index,
    # )
    append_jsonl(
        diagnostics_path,
        "dataset_diagnostic_plots_written",
        plot_dir=str(options.data_dir / "dataset_plots"),
        duration_s=time.perf_counter() - dataset_plot_t0,
    )

    weights_dst = state_dir / "tokenizer.weights.h5"
    anomaly_weights_path = state_dir / "anomaly.weights.h5"
    log_dir = state_dir / "tokenizer_train_log"
    mapper_params = dict(vq.mapper_params)
    sampling_rate_hz = float(sampling_profile["sampling_rate_hz"])
    post_cutoff_duration_s = float(sampling_profile["post_cutoff_duration"])
    resolved_windowing = _resolve_motor_windowing(
        mapper=vq.window_mapper,
        mapper_params=mapper_params,
        sample_rate_hz=sampling_rate_hz,
        decimation_factor=decimation_factor,
        lowpass_cutoff_hz=(
            float(options.dataset.lowpass_cutoff_hz)
            if options.dataset.lowpass_cutoff_hz is not None
            else None
        ),
        window_duration_ms=float(options.dataset.window_duration_ms),
        hop_ms=float(options.dataset.hop_ms),
        timeslices=int(options.dataset.timeslices),
    )
    effective_window_size = int(resolved_windowing["window_size"])
    token_stride = int(resolved_windowing["stride"])
    training_stride = int(vq.stride)
    if training_stride <= 0:
        raise ValueError("vqvae_options.stride must be > 0")
    samples_per_timeslice = int(resolved_windowing["samples_per_timeslice"])
    actual_window_duration_ms = float(resolved_windowing["actual_window_duration_ms"])
    actual_hop_ms = float(resolved_windowing["actual_hop_ms"])
    mapper_params = dict(
        cast(dict[str, Any], resolved_windowing["resolved_mapper_params"])
    )
    if vq.tokenizer == "bucket":
        mapper_params.setdefault("bucket_stride", int(token_stride))
        bucket_stride = int(mapper_params.get("bucket_stride", 1))
        if bucket_stride > 1:
            tokenizer_series, tokenizer_run_index = _downsample_series_by_run(
                series=tokenizer_series,
                run_index=tokenizer_run_index,
                stride=bucket_stride,
            )
            transformer_train_series, transformer_train_run_index = (
                _downsample_series_by_run(
                    series=transformer_train_series,
                    run_index=transformer_train_run_index,
                    stride=bucket_stride,
                )
            )
            transformer_val_series, transformer_val_run_index = (
                _downsample_series_by_run(
                    series=transformer_val_series,
                    run_index=transformer_val_run_index,
                    stride=bucket_stride,
                )
            )
            healthy_test_series, healthy_test_run_index = _downsample_series_by_run(
                series=healthy_test_series,
                run_index=healthy_test_run_index,
                stride=bucket_stride,
            )
            broken_series, broken_run_index = _downsample_series_by_run(
                series=broken_series,
                run_index=broken_run_index,
                stride=bucket_stride,
            )

    append_jsonl(
        diagnostics_path,
        "motor_signal_preprocessing",
        run_duration_s=run_duration,
        post_cutoff_duration_s=post_cutoff_duration_s,
        startup_trim_samples=trim_start_samples,
        sampling_rate_hz=sampling_rate_hz,
        decimation_factor=decimation_factor,
        configured_window_duration_ms=float(options.dataset.window_duration_ms),
        configured_hop_ms=float(options.dataset.hop_ms),
        configured_timeslices=int(options.dataset.timeslices),
        configured_vq_train_stride=int(vq.stride),
        samples_per_timeslice=samples_per_timeslice,
        actual_window_duration_ms=actual_window_duration_ms,
        actual_hop_ms=actual_hop_ms,
        effective_window_size=int(effective_window_size),
        token_stride=int(token_stride),
        training_stride=int(training_stride),
    )

    print(
        "[phase] preprocessing "
        f"decimation={decimation_factor} "
        f"sampling_rate_hz={sampling_rate_hz:.1f} "
        f"window_size={effective_window_size} "
        f"token_stride={token_stride} train_stride={training_stride} "
        f"actual_window_ms={actual_window_duration_ms:.3f} actual_hop_ms={actual_hop_ms:.3f}"
    )

    if vq.window_mapper == "cdf_image" and "bin_edges" not in mapper_params:
        edge_t0 = time.perf_counter()
        num_bins = mapper_params.get("num_bins", None)
        if num_bins is None:
            raise ValueError(
                "cdf_image requires either mapper_params.bin_edges or mapper_params.num_bins"
            )
        mapper_params["bin_edges"] = list(
            get_bin_edges(tokenizer_series, int(num_bins))
        )
        append_jsonl(
            diagnostics_path,
            "mapper_bin_edges_created",
            mapper=vq.window_mapper,
            num_bins=int(num_bins),
            duration_s=time.perf_counter() - edge_t0,
        )

    pretrain_plot_t0 = time.perf_counter()
    _save_pretrain_window_plots(
        data_dir=options.data_dir,
        model_name=str(options.name),
        channel=str(options.dataset.channel),
        mapper=str(vq.window_mapper),
        window_size=int(effective_window_size),
        stride=int(training_stride),
        mapper_params=mapper_params,
        series=tokenizer_series,
        run_index=tokenizer_run_index,
        max_runs=4,
    )
    append_jsonl(
        diagnostics_path,
        "pretrain_window_plots_written",
        plot_dir=str(options.data_dir / "pretrain_window_plots"),
        duration_s=time.perf_counter() - pretrain_plot_t0,
    )
    print(f"[phase] finished pretrain window plots")

    vq_effective = copy.deepcopy(vq)
    vq_effective.window_size = int(effective_window_size)
    vq_effective.stride = int(training_stride)
    vq_effective.mapper_params = dict(mapper_params)

    window_cache_dir = state_dir / "window_cache"
    effective_retrain_models = False if eval_only else bool(retrain_models)

    if (
        eval_only
        and _tokenizer_uses_weights(str(vq.tokenizer))
        and not weights_dst.exists()
    ):
        raise FileNotFoundError(
            "--eval-only requires existing tokenizer weights at " f"{weights_dst}"
        )
    if eval_only and not anomaly_weights_path.exists():
        raise FileNotFoundError(
            "--eval-only requires existing anomaly weights at "
            f"{anomaly_weights_path}"
        )

    segment_lengths = [int(item["length"]) for item in tokenizer_run_index]
    tokenizer_validation_split = float(options.dataset.tokenizer_validation_split)
    if not (0.0 <= tokenizer_validation_split < 1.0):
        raise ValueError("dataset.tokenizer_validation_split must be in [0, 1)")
    model = None
    train_t0 = time.perf_counter()
    if prepare_cache_only:
        if vq.tokenizer in {"trivial", "bucket"}:
            append_jsonl(
                diagnostics_path,
                "window_cache_skipped",
                reason=f"{vq.tokenizer} tokenizer does not use window cache",
            )
            print(
                "[phase] cache-only requested but tokenizer="
                f"{vq.tokenizer}, skipping cache"
            )
        else:
            cache_mapper = "raw" if vq.tokenizer == "sax" else vq.window_mapper
            cache_mapper_params: dict[str, Any] = (
                {} if vq.tokenizer == "sax" else dict(mapper_params)
            )
            print(
                "[phase] starting dataset caching "
                f"signal={options.dataset.channel} mapper={cache_mapper} "
                f"stride={training_stride} window_size={effective_window_size}"
            )
            cache_info = prepare_segment_window_cache(
                cache_dir=window_cache_dir,
                ds=tokenizer_series,
                segment_lengths=segment_lengths,
                stride=training_stride,
                mapper=cast(Any, cache_mapper),
                window_size=effective_window_size,
                mapper_params=cache_mapper_params,
                validation_split=tokenizer_validation_split,
            )
            append_jsonl(
                diagnostics_path,
                "window_cache_prepared_only",
                train_path=str(cache_info.train_path),
                val_path=str(cache_info.val_path) if cache_info.val_path else None,
                train_count=int(cache_info.train_count),
                val_count=int(cache_info.val_count),
                sample_shape=list(cache_info.sample_shape),
            )
            print(
                "[phase] finished dataset caching "
                f"train_windows={int(cache_info.train_count)} "
                f"val_windows={int(cache_info.val_count)}"
            )
    elif vq.tokenizer == "classical":
        print(
            "[phase] starting training "
            f"tokenizer={vq.tokenizer} mapper={vq.window_mapper}"
        )
        model = train_tokenizer(
            ds=tokenizer_series,
            stride=training_stride,
            vocabulary_size=vq.vocabulary_size,
            layer_count=vq.layer_count,
            weights_dst=weights_dst,
            log_dir=log_dir,
            retrain_models=effective_retrain_models,
            dropout_rate=vq.dropout_rate,
            patience=vq.patience,
            epochs=vq.epochs,
            mapper=vq.window_mapper,
            window_size=effective_window_size,
            hidden_dims=vq.hidden_dims,
            segment_lengths=segment_lengths,
            window_cache_dir=window_cache_dir,
            embedding_dims=vq.embedding_dims,
            tokenizer_batch_size=vq_effective.tokenizer_batch_size,
            tokenizer_learning_rate=vq_effective.tokenizer_learning_rate,
            **mapper_params,
        )
        print("[phase] finished training tokenizer=classical")
    elif vq.tokenizer == "k_means":
        print(
            "[phase] starting training "
            f"tokenizer={vq.tokenizer} mapper={vq.window_mapper}"
        )
        stub = SimpleNamespace(
            dataset_id=-1,
            vqvae_options=vq_effective,
            tokenizer_weights_path=weights_dst,
            custom_state=state_dir,
        )
        model = kmeans_tokenizer.get_vqvae_model(
            experiment_options=cast(Any, stub),
            retrain_models=effective_retrain_models,
            segment_lengths=segment_lengths,
            train_ds=tokenizer_series,
            window_cache_dir=window_cache_dir,
        )
        print("[phase] finished training tokenizer=k_means")
    elif vq.tokenizer == "cnn":
        print(
            "[phase] starting training "
            f"tokenizer={vq.tokenizer} mapper={vq.window_mapper}"
        )
        stub = SimpleNamespace(
            dataset_id=-1,
            vqvae_options=vq_effective,
            tokenizer_weights_path=weights_dst,
            custom_state=state_dir,
        )
        model = cnn_tokenizer.get_vqvae_model(
            experiment_options=cast(Any, stub),
            retrain_models=effective_retrain_models,
            segment_lengths=segment_lengths,
            train_ds=tokenizer_series,
            window_cache_dir=window_cache_dir,
        )
        print("[phase] finished training tokenizer=cnn")
    elif vq.tokenizer == "trivial":
        print(
            "[phase] starting quantization "
            f"tokenizer={vq.tokenizer} mapper={vq.window_mapper}"
        )
        _ = trivial_tokenizer.to_tokens(
            tokenizer_series,
            cast(Any, SimpleNamespace(vqvae_options=vq_effective)),
        )
        print("[phase] finished quantization tokenizer=trivial")
    elif vq.tokenizer == "bucket":
        print(
            "[phase] starting baseline fit "
            f"tokenizer={vq.tokenizer} mapper={vq.window_mapper}"
        )
        model = SimpleBucketingTokenizer(
            n_bins=max(2, int(vq.vocabulary_size)),
            min_val=(
                float(vq_effective.mapper_params["bucket_min"])
                if "bucket_min" in vq_effective.mapper_params
                else None
            ),
            max_val=(
                float(vq_effective.mapper_params["bucket_max"])
                if "bucket_max" in vq_effective.mapper_params
                else None
            ),
        )
        model.fit(np.asarray(tokenizer_series, dtype=np.float32).reshape(-1))
        append_jsonl(
            diagnostics_path,
            "baseline_tokenizer_fitted",
            tokenizer="bucket",
            fit_source="raw_series",
            token_mode="pointwise_raw",
            n_bins=int(model.n_bins),
            min_val=float(model.min_val if model.min_val is not None else 0.0),
            max_val=float(model.max_val if model.max_val is not None else 0.0),
        )
        print("[phase] finished baseline fit tokenizer=bucket")
    elif vq.tokenizer == "sax":
        print(
            "[phase] starting baseline fit "
            f"tokenizer={vq.tokenizer} mapper={vq.window_mapper}"
        )
        fit_from_cache = bool(
            vq_effective.mapper_params.get("baseline_fit_from_cache", True)
        )
        sax_alphabet_size = int(
            vq_effective.mapper_params.get(
                "sax_alphabet_size", min(8, max(2, int(vq.vocabulary_size)))
            )
        )
        sax_segments = int(vq_effective.mapper_params.get("sax_n_segments", 8))
        model = SAXTokenizer(
            alphabet_size=max(2, sax_alphabet_size),
            n_segments=max(1, sax_segments),
            max_vocab_size=max(1, int(vq.vocabulary_size)),
        )
        fit_source = "series_windows"
        if fit_from_cache:
            cache_info = prepare_segment_window_cache(
                cache_dir=window_cache_dir,
                ds=tokenizer_series,
                segment_lengths=segment_lengths,
                stride=training_stride,
                mapper=cast(Any, "raw"),
                window_size=effective_window_size,
                mapper_params={},
                validation_split=tokenizer_validation_split,
            )
            model.fit_from_tfrecord_cache(
                train_path=cache_info.train_path,
                sample_shape=cache_info.sample_shape,
            )
            fit_source = "window_cache"
        else:
            model.fit_windows(
                iter_windows_for_segments(
                    ds=np.asarray(tokenizer_series, dtype=np.float32).reshape(-1),
                    segment_lengths=segment_lengths,
                    stride=int(training_stride),
                    mapper=cast(Any, "raw"),
                    window_size=int(effective_window_size),
                )
            )
        append_jsonl(
            diagnostics_path,
            "baseline_tokenizer_fitted",
            tokenizer="sax",
            fit_source=fit_source,
            token_mode="window_raw",
            alphabet_size=int(model.alphabet_size),
            n_segments=int(model.n_segments),
            vocab_size=int(len(model.word_to_id)),
            unknown_token_id=(
                int(model.unknown_token_id)
                if model.unknown_token_id is not None
                else None
            ),
        )
        print("[phase] finished baseline fit tokenizer=sax")
    else:
        raise ValueError(f"Unsupported tokenizer for motor experiments: {vq.tokenizer}")
    append_jsonl(
        diagnostics_path,
        "tokenizer_train_finished",
        tokenizer=vq.tokenizer,
        duration_s=time.perf_counter() - train_t0,
        window_cache_dir=str(window_cache_dir),
    )

    if model is not None:
        summary_fn = getattr(model, "summary", None)
        if callable(summary_fn):
            summary_fn()

    recon_plot_t0 = time.perf_counter()
    _save_tokenizer_reconstruction_plots(
        data_dir=options.data_dir,
        model=model,
        tokenizer_id=str(vq.tokenizer),
        mapper=str(vq.window_mapper),
        window_size=int(effective_window_size),
        stride=int(training_stride),
        mapper_params=mapper_params,
        model_name=str(options.name),
        channel=str(options.dataset.channel),
        val_series=healthy_test_series,
        val_run_index=healthy_test_run_index,
        broken_series=broken_series,
        broken_run_index=broken_run_index,
    )
    append_jsonl(
        diagnostics_path,
        "tokenizer_reconstruction_plots_written",
        plot_dir=str(options.data_dir / "reconstruction_plots"),
        duration_s=time.perf_counter() - recon_plot_t0,
    )

    train_tokens_path = options.data_dir / "train_tokens"
    transformer_val_tokens_path = options.data_dir / "val_tokens"
    eval_tokens_path = options.data_dir / "all_tokens.csv"
    eval_labels_path = options.data_dir / "eval_labels.csv"
    eval_true_labels_path = options.data_dir / "eval_true_labels.csv"
    eval_region_path = options.data_dir / "eval_region.json"
    eval_scores_path = options.data_dir / "eval.csv"

    if not prepare_cache_only:
        print("[phase] starting motor tokenization for anomaly pipeline")
        token_t0 = time.perf_counter()
        transformer_train_tokens = _tokenize_series_with_model(
            ds=transformer_train_series,
            model=model,
            tokenizer_id=vq.tokenizer,
            mapper=vq.window_mapper,
            stride=token_stride,
            window_size=effective_window_size,
            mapper_params=mapper_params,
            token_options=vq_effective,
            cache_dir=state_dir / "tokenize_window_cache" / "transformer_train",
            segment_lengths=[
                int(item["length"]) for item in transformer_train_run_index
            ],
        )
        transformer_val_tokens = _tokenize_series_with_model(
            ds=transformer_val_series,
            model=model,
            tokenizer_id=vq.tokenizer,
            mapper=vq.window_mapper,
            stride=token_stride,
            window_size=effective_window_size,
            mapper_params=mapper_params,
            token_options=vq_effective,
            cache_dir=state_dir / "tokenize_window_cache" / "transformer_val",
            segment_lengths=[int(item["length"]) for item in transformer_val_run_index],
        )
        tokenizer_train_tokens_for_threshold = _tokenize_series_with_model(
            ds=tokenizer_series,
            model=model,
            tokenizer_id=vq.tokenizer,
            mapper=vq.window_mapper,
            stride=token_stride,
            window_size=effective_window_size,
            mapper_params=mapper_params,
            token_options=vq_effective,
            cache_dir=state_dir / "tokenize_window_cache" / "tokenizer_train",
            segment_lengths=[int(item["length"]) for item in tokenizer_run_index],
        )
        healthy_test_tokens = _tokenize_series_with_model(
            ds=healthy_test_series,
            model=model,
            tokenizer_id=vq.tokenizer,
            mapper=vq.window_mapper,
            stride=token_stride,
            window_size=effective_window_size,
            mapper_params=mapper_params,
            token_options=vq_effective,
            cache_dir=state_dir / "tokenize_window_cache" / "healthy_test",
            segment_lengths=[int(item["length"]) for item in healthy_test_run_index],
        )
        broken_tokens = _tokenize_series_with_model(
            ds=broken_series,
            model=model,
            tokenizer_id=vq.tokenizer,
            mapper=vq.window_mapper,
            stride=token_stride,
            window_size=effective_window_size,
            mapper_params=mapper_params,
            token_options=vq_effective,
            cache_dir=state_dir / "tokenize_window_cache" / "broken_all",
            segment_lengths=[int(item["length"]) for item in broken_run_index],
        )
        if transformer_train_tokens.size == 0:
            raise ValueError(
                "No train tokens produced for transformer healthy training split"
            )
        if transformer_val_tokens.size == 0:
            raise ValueError(
                "No validation tokens produced for transformer healthy validation split"
            )
        if healthy_test_tokens.size == 0:
            raise ValueError("No tokens produced for healthy test split")
        if broken_tokens.size == 0:
            raise ValueError("No tokens produced for broken-fault evaluation split")

        eval_tokens = np.concatenate([healthy_test_tokens, broken_tokens]).astype(
            np.int32, copy=False
        )

        transformer_train_run_tokens = _split_tokens_by_run(
            tokens=transformer_train_tokens,
            run_index=transformer_train_run_index,
            tokenizer_id=vq.tokenizer,
            window_size=effective_window_size,
            stride=token_stride,
        )
        transformer_val_run_tokens = _split_tokens_by_run(
            tokens=transformer_val_tokens,
            run_index=transformer_val_run_index,
            tokenizer_id=vq.tokenizer,
            window_size=effective_window_size,
            stride=token_stride,
        )
        tokenizer_train_run_tokens_for_threshold = _split_tokens_by_run(
            tokens=tokenizer_train_tokens_for_threshold,
            run_index=tokenizer_run_index,
            tokenizer_id=vq.tokenizer,
            window_size=effective_window_size,
            stride=token_stride,
        )

        train_tokens_path.mkdir(parents=True, exist_ok=True)
        transformer_val_tokens_path.mkdir(parents=True, exist_ok=True)
        for path in train_tokens_path.glob("*.csv"):
            path.unlink()
        for path in transformer_val_tokens_path.glob("*.csv"):
            path.unlink()

        for rec in transformer_train_run_tokens:
            meta = cast(dict[str, Any], rec["meta"])
            tokens_run = np.asarray(rec["tokens"], dtype=np.int32)
            run_id = int(meta["run_id"])
            load_key = str(meta["load_key"])
            fault_class = str(meta["fault_class"])
            channel = str(meta["channel"])
            bars = _broken_bar_count(fault_class)
            bars_label = "healthy" if bars == 0 else f"{bars}b"
            file_stem = f"{channel}_{load_key}_{bars_label}_run{run_id:02d}"
            np.savetxt(
                train_tokens_path / f"{file_stem}.csv",
                tokens_run,
                delimiter=",",
                fmt="%d",
            )

        for rec in transformer_val_run_tokens:
            meta = cast(dict[str, Any], rec["meta"])
            tokens_run = np.asarray(rec["tokens"], dtype=np.int32)
            run_id = int(meta["run_id"])
            load_key = str(meta["load_key"])
            fault_class = str(meta["fault_class"])
            channel = str(meta["channel"])
            bars = _broken_bar_count(fault_class)
            bars_label = "healthy" if bars == 0 else f"{bars}b"
            file_stem = f"{channel}_{load_key}_{bars_label}_run{run_id:02d}"
            np.savetxt(
                transformer_val_tokens_path / f"{file_stem}.csv",
                tokens_run,
                delimiter=",",
                fmt="%d",
            )

        np.savetxt(eval_tokens_path, eval_tokens, delimiter=",", fmt="%d")

        healthy_eval_token_count = int(healthy_test_tokens.shape[0])
        anomaly_start_token = healthy_eval_token_count
        eval_region = {
            "healthy_transformer_val_token_count": int(transformer_val_tokens.shape[0]),
            "healthy_tokenizer_train_token_count": int(
                tokenizer_train_tokens_for_threshold.shape[0]
            ),
            "healthy_test_token_count": int(healthy_test_tokens.shape[0]),
            "healthy_eval_token_count": healthy_eval_token_count,
            "broken_token_count": int(broken_tokens.shape[0]),
            "anomaly_start_token": anomaly_start_token,
            "anomaly_end_token": int(eval_tokens.shape[0]),
            "anomaly_fault_classes": anomaly_fault_classes,
            "tokenizer_runs": tokenizer_runs,
            "transformer_train_runs": transformer_train_runs,
            "transformer_val_runs": transformer_val_runs,
            "healthy_test_runs": healthy_test_runs,
        }
        eval_region_path.write_text(json.dumps(eval_region, indent=2), encoding="utf-8")
        append_jsonl(
            diagnostics_path,
            "motor_tokens_written",
            transformer_train_tokens=int(transformer_train_tokens.shape[0]),
            transformer_val_tokens=int(transformer_val_tokens.shape[0]),
            tokenizer_train_tokens_for_threshold=int(
                tokenizer_train_tokens_for_threshold.shape[0]
            ),
            transformer_train_token_runs=int(len(transformer_train_run_tokens)),
            transformer_val_token_runs=int(len(transformer_val_run_tokens)),
            tokenizer_train_token_runs_for_threshold=int(
                len(tokenizer_train_run_tokens_for_threshold)
            ),
            transformer_train_tokens_dir=str(train_tokens_path),
            transformer_val_tokens_dir=str(transformer_val_tokens_path),
            healthy_test_tokens=int(healthy_test_tokens.shape[0]),
            broken_tokens=int(broken_tokens.shape[0]),
            eval_tokens=int(eval_tokens.shape[0]),
            duration_s=time.perf_counter() - token_t0,
        )
        print(
            "[phase] finished tokenization "
            f"transformer_train={int(transformer_train_tokens.shape[0])} "
            f"transformer_val={int(transformer_val_tokens.shape[0])} "
            f"healthy_test={int(healthy_test_tokens.shape[0])} "
            f"broken={int(broken_tokens.shape[0])}"
        )

        if anomaly_weights_path.exists() and not effective_retrain_models:
            append_jsonl(
                diagnostics_path,
                "anomaly_weights_reused",
                weights_path=str(anomaly_weights_path),
            )
            print(f"[phase] reusing anomaly weights path={anomaly_weights_path}")
        elif anomaly_weights_path.exists() and effective_retrain_models:
            append_jsonl(
                diagnostics_path,
                "anomaly_weights_retrain_requested",
                weights_path=str(anomaly_weights_path),
            )
            print(
                "[phase] anomaly weights found, but retrain requested "
                f"path={anomaly_weights_path}"
            )
        else:
            append_jsonl(
                diagnostics_path,
                "anomaly_weights_missing",
                weights_path=str(anomaly_weights_path),
            )
            print(f"[phase] anomaly weights missing path={anomaly_weights_path}")

        print("[phase] starting anomaly transformer analysis")
        anomaly_t0 = time.perf_counter()
        motor_anomaly_options = SimpleNamespace(
            transformer_options=options.transformer_options,
            vqvae_options=vq_effective,
            custom_state=state_dir,
        )
        run_anomaly_analysis(
            data_src=train_tokens_path,
            val_data_src=transformer_val_tokens_path,
            eval_data_src=eval_tokens_path,
            eval_dst=eval_scores_path,
            wpath=anomaly_weights_path,
            experiment_options=cast(Any, motor_anomaly_options),
            retrain_models=effective_retrain_models,
            reassess=bool(force_reeval),
        )

        scores = np.loadtxt(eval_scores_path, dtype=np.float32, delimiter=",")
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        anomaly_model = build_anomaly_model(options.transformer_options)
        anomaly_model.load_weights(str(anomaly_weights_path))
        transformer_prefix = int(options.transformer_options.max_sequence_length)
        anomaly_start_score = min(
            int(scores.shape[0]),
            transformer_prefix + int(anomaly_start_token),
        )
        labels = np.zeros(scores.shape[0], dtype=np.int32)
        labels[anomaly_start_score:] = 1
        np.savetxt(eval_true_labels_path, labels, delimiter=",", fmt="%d")

        validation_score_runs: list[np.ndarray] = []
        for rec in transformer_val_run_tokens:
            tokens_run = np.asarray(rec["tokens"], dtype=np.int32)
            validation_score_runs.append(
                _eval_token_sequence(
                    tokens=tokens_run,
                    model=anomaly_model,
                    max_sequence_length=int(
                        options.transformer_options.max_sequence_length
                    ),
                    window_prefix=int(options.transformer_options.max_sequence_length),
                    batch_sz=1024,
                )
            )
        tokenizer_train_score_runs_for_threshold: list[np.ndarray] = []
        for rec in tokenizer_train_run_tokens_for_threshold:
            tokens_run = np.asarray(rec["tokens"], dtype=np.int32)
            tokenizer_train_score_runs_for_threshold.append(
                _eval_token_sequence(
                    tokens=tokens_run,
                    model=anomaly_model,
                    max_sequence_length=int(
                        options.transformer_options.max_sequence_length
                    ),
                    window_prefix=int(options.transformer_options.max_sequence_length),
                    batch_sz=1024,
                )
            )
        validation_eval_scores = (
            np.concatenate(validation_score_runs).astype(np.float32, copy=False)
            if validation_score_runs
            else np.asarray([], dtype=np.float32)
        )
        tokenizer_train_eval_scores_for_threshold = (
            np.concatenate(tokenizer_train_score_runs_for_threshold).astype(
                np.float32, copy=False
            )
            if tokenizer_train_score_runs_for_threshold
            else np.asarray([], dtype=np.float32)
        )
        threshold_fit_score_runs = list(validation_score_runs) + list(
            tokenizer_train_score_runs_for_threshold
        )
        threshold_fit_eval_scores = (
            np.concatenate(threshold_fit_score_runs).astype(np.float32, copy=False)
            if threshold_fit_score_runs
            else np.asarray([], dtype=np.float32)
        )
        score_average_window_size = int(options.dataset.eval_sliding_window_size)
        threshold_source = "healthy_transformer_val_plus_tokenizer_train_sliding_average_mean_plus_stddev"
        threshold_stddev_multiplier = float(
            options.dataset.eval_sliding_stddev_multiplier
        )
        (
            threshold_fit_eval_mean,
            threshold_fit_eval_std,
            threshold_fit_eval_max,
            threshold,
            threshold_fit_eval_averages,
        ) = _healthy_validation_sliding_average_threshold(
            validation_score_runs=threshold_fit_score_runs,
            window_size=score_average_window_size,
            stddev_multiplier=threshold_stddev_multiplier,
        )
        print(
            "[phase] validation sliding threshold "
            f"window={score_average_window_size} "
            f"mean={threshold_fit_eval_mean:.4f} "
            f"std={threshold_fit_eval_std:.4f} "
            f"max={threshold_fit_eval_max:.4f} "
            f"threshold={threshold:.4f}"
        )

        # Per-run evaluation and plots
        run_eval_dir = options.data_dir / "eval_runs"
        run_sliding_dir = options.data_dir / "eval_run_sliding_averages"
        run_plot_dir = options.data_dir / "eval_plots"
        run_token_dir = options.data_dir / "eval_run_tokens"
        token_dist_dir = options.data_dir / "token_distributions"
        run_eval_dir.mkdir(parents=True, exist_ok=True)
        run_sliding_dir.mkdir(parents=True, exist_ok=True)
        run_plot_dir.mkdir(parents=True, exist_ok=True)
        run_token_dir.mkdir(parents=True, exist_ok=True)
        token_dist_dir.mkdir(parents=True, exist_ok=True)

        run_records = _split_tokens_by_run(
            tokens=healthy_test_tokens,
            run_index=healthy_test_run_index,
            tokenizer_id=vq.tokenizer,
            window_size=effective_window_size,
            stride=token_stride,
        ) + _split_tokens_by_run(
            tokens=broken_tokens,
            run_index=broken_run_index,
            tokenizer_id=vq.tokenizer,
            window_size=effective_window_size,
            stride=token_stride,
        )

        per_run_summary: list[dict[str, Any]] = []
        per_run_token_distribution: list[dict[str, Any]] = []
        predicted_label_runs: list[np.ndarray] = []
        total_run_hits = 0
        run_tp = 0
        run_fp = 0
        run_tn = 0
        run_fn = 0
        by_load_run_stats: dict[str, dict[str, int]] = {}
        healthy_run_total = 0
        healthy_run_hits = 0
        broken_run_total = 0
        broken_run_hits = 0
        by_fault_counts: dict[str, np.ndarray] = {
            "healthy": np.zeros(
                (int(options.transformer_options.vocab_sz),), dtype=np.int64
            ),
            "broken": np.zeros(
                (int(options.transformer_options.vocab_sz),), dtype=np.int64
            ),
        }
        by_load_counts: dict[str, np.ndarray] = {}

        def _accumulate_counts(dst: np.ndarray, src: np.ndarray) -> np.ndarray:
            if dst.shape[0] < src.shape[0]:
                grown = np.zeros((src.shape[0],), dtype=np.int64)
                grown[: dst.shape[0]] = dst
                dst = grown
            dst[: src.shape[0]] += src
            return dst

        def _get_load_run_stats(load_key: str) -> dict[str, int]:
            stats = by_load_run_stats.get(load_key)
            if stats is None:
                stats = {
                    "tp": 0,
                    "fp": 0,
                    "tn": 0,
                    "fn": 0,
                    "run_hits": 0,
                    "total_runs": 0,
                    "healthy_runs": 0,
                    "healthy_run_hits": 0,
                    "broken_runs": 0,
                    "broken_run_hits": 0,
                }
                by_load_run_stats[load_key] = stats
            return stats

        for rec in run_records:
            meta = cast(dict[str, Any], rec["meta"])
            tokens_run = np.asarray(rec["tokens"], dtype=np.int32)
            load_key = str(meta["load_key"])
            scores_run = _eval_token_sequence(
                tokens=tokens_run,
                model=anomaly_model,
                max_sequence_length=int(
                    options.transformer_options.max_sequence_length
                ),
                window_prefix=int(options.transformer_options.max_sequence_length),
                batch_sz=1024,
            )

            fault_class = str(meta["fault_class"])
            sliding_average_scores, predicted_run_scores = _sliding_average_predictions(
                scores=scores_run,
                window_size=score_average_window_size,
                threshold=threshold,
            )
            anomaly_hit_count = int(np.count_nonzero(predicted_run_scores))
            expected_anomaly_run = fault_class != "healthy"
            predicted_anomaly_run = bool(np.any(predicted_run_scores))
            run_hit = predicted_anomaly_run == expected_anomaly_run
            total_run_hits += int(run_hit)
            load_stats = _get_load_run_stats(load_key)
            load_stats["total_runs"] += 1
            load_stats["run_hits"] += int(run_hit)
            if predicted_anomaly_run:
                if expected_anomaly_run:
                    run_tp += 1
                    load_stats["tp"] += 1
                else:
                    run_fp += 1
                    load_stats["fp"] += 1
            else:
                if expected_anomaly_run:
                    run_fn += 1
                    load_stats["fn"] += 1
                else:
                    run_tn += 1
                    load_stats["tn"] += 1
            if expected_anomaly_run:
                broken_run_total += 1
                broken_run_hits += int(run_hit)
                load_stats["broken_runs"] += 1
                load_stats["broken_run_hits"] += int(run_hit)
            else:
                healthy_run_total += 1
                healthy_run_hits += int(run_hit)
                load_stats["healthy_runs"] += 1
                load_stats["healthy_run_hits"] += int(run_hit)

            run_id = int(meta["run_id"])
            channel = str(meta["channel"])
            bars = _broken_bar_count(fault_class)
            bars_label = "healthy" if bars == 0 else f"{bars}b"
            file_stem = f"{channel}_{load_key}_{bars_label}_run{run_id:02d}"

            np.savetxt(
                run_token_dir / f"{file_stem}.csv",
                tokens_run,
                delimiter=",",
                fmt="%d",
            )
            np.savetxt(
                run_eval_dir / f"{file_stem}.csv",
                scores_run,
                delimiter=",",
            )
            np.savetxt(
                run_sliding_dir / f"{file_stem}.csv",
                sliding_average_scores,
                delimiter=",",
            )
            _plot_run_scores(
                dst=run_plot_dir / f"{file_stem}.png",
                scores=scores_run,
                sliding_average_scores=sliding_average_scores,
                sliding_window_size=score_average_window_size,
                threshold=float(threshold),
                model_name=str(options.name),
                load_key=load_key,
                fault_class=fault_class,
                channel=channel,
                hop_seconds=float(actual_hop_ms) / 1000.0,
            )
            predicted_label_runs.append(
                predicted_run_scores.astype(np.int32, copy=False)
            )

            per_run_summary.append(
                {
                    "file_stem": file_stem,
                    "channel": channel,
                    "load_key": load_key,
                    "fault_class": fault_class,
                    "broken_bars": bars,
                    "run_id": run_id,
                    "token_count": int(tokens_run.shape[0]),
                    "score_count": int(scores_run.shape[0]),
                    "anomaly_hit_count": anomaly_hit_count,
                    "sliding_average_window_size": int(score_average_window_size),
                    "sliding_average_count": int(
                        max(scores_run.shape[0] - score_average_window_size + 1, 0)
                    ),
                    "sliding_average_hit_count": anomaly_hit_count,
                    "expected_anomaly_run": bool(expected_anomaly_run),
                    "predicted_anomaly_run": bool(predicted_anomaly_run),
                    "expected_run_label": (
                        "anomalous" if expected_anomaly_run else "healthy"
                    ),
                    "predicted_run_label": (
                        "anomalous" if predicted_anomaly_run else "healthy"
                    ),
                    "run_hit": bool(run_hit),
                    "max_score": (
                        float(np.max(scores_run)) if scores_run.size > 0 else 0.0
                    ),
                    "max_sliding_average": (
                        float(
                            np.nanmax(
                                np.asarray(sliding_average_scores, dtype=np.float32)
                            )
                        )
                        if np.any(np.isfinite(sliding_average_scores))
                        else None
                    ),
                    "threshold": float(threshold),
                }
            )

            run_counts = _token_histogram(
                tokens=tokens_run,
                vocab_size=int(options.transformer_options.vocab_sz),
            )
            run_dist = _token_distribution_from_counts(run_counts)
            top_k = min(10, int(run_counts.shape[0]))
            top_ids = (
                np.argsort(run_counts)[-top_k:][::-1] if top_k > 0 else np.array([])
            )
            per_run_token_distribution.append(
                {
                    "file_stem": file_stem,
                    "channel": channel,
                    "load_key": load_key,
                    "fault_class": fault_class,
                    "run_id": run_id,
                    "token_count": int(tokens_run.shape[0]),
                    "used_token_count": int(np.count_nonzero(run_counts)),
                    "counts": run_counts.astype(np.int64).tolist(),
                    "distribution": run_dist.astype(np.float64).tolist(),
                    "top_tokens": [
                        {
                            "token": int(tid),
                            "count": int(run_counts[int(tid)]),
                            "share": float(run_dist[int(tid)]),
                        }
                        for tid in top_ids
                    ],
                }
            )

            fault_group = "healthy" if fault_class == "healthy" else "broken"
            by_fault_counts[fault_group] = _accumulate_counts(
                by_fault_counts[fault_group], run_counts
            )
            load_counts = by_load_counts.get(load_key)
            if load_counts is None:
                by_load_counts[load_key] = run_counts.copy()
            else:
                by_load_counts[load_key] = _accumulate_counts(load_counts, run_counts)

        (state_dir / "motor_run_eval_summary.json").write_text(
            json.dumps(per_run_summary, indent=2), encoding="utf-8"
        )
        predicted = (
            np.concatenate(predicted_label_runs).astype(np.int32, copy=False)
            if predicted_label_runs
            else np.asarray([], dtype=np.int32)
        )
        if predicted.shape[0] != scores.shape[0]:
            raise ValueError(
                "Predicted label count does not match eval score count "
                f"(predicted={predicted.shape[0]} scores={scores.shape[0]})"
            )
        np.savetxt(eval_labels_path, predicted, delimiter=",", fmt="%d")

        precision, recall, f1 = _binary_metrics_from_counts(
            tp=run_tp,
            fp=run_fp,
            fn=run_fn,
        )
        balanced_precision, balanced_recall, npv, specificity = (
            _balanced_metrics_from_counts(
                tp=run_tp,
                fp=run_fp,
                tn=run_tn,
                fn=run_fn,
            )
        )
        run_hit_rate = float(total_run_hits / max(len(per_run_summary), 1))
        per_load_metrics: dict[str, dict[str, float | int]] = {}
        for load_key in sorted(by_load_run_stats):
            load_stats = by_load_run_stats[load_key]
            load_precision, load_recall, load_f1 = _binary_metrics_from_counts(
                tp=int(load_stats["tp"]),
                fp=int(load_stats["fp"]),
                fn=int(load_stats["fn"]),
            )
            (
                load_balanced_precision,
                load_balanced_recall,
                load_npv,
                load_specificity,
            ) = _balanced_metrics_from_counts(
                tp=int(load_stats["tp"]),
                fp=int(load_stats["fp"]),
                tn=int(load_stats["tn"]),
                fn=int(load_stats["fn"]),
            )
            per_load_metrics[load_key] = {
                "total_runs": int(load_stats["total_runs"]),
                "run_hits": int(load_stats["run_hits"]),
                "run_hit_rate": float(
                    int(load_stats["run_hits"]) / max(int(load_stats["total_runs"]), 1)
                ),
                "healthy_runs": int(load_stats["healthy_runs"]),
                "healthy_run_hits": int(load_stats["healthy_run_hits"]),
                "healthy_hit_rate": float(
                    int(load_stats["healthy_run_hits"])
                    / max(int(load_stats["healthy_runs"]), 1)
                ),
                "broken_runs": int(load_stats["broken_runs"]),
                "broken_run_hits": int(load_stats["broken_run_hits"]),
                "broken_hit_rate": float(
                    int(load_stats["broken_run_hits"])
                    / max(int(load_stats["broken_runs"]), 1)
                ),
                "true_positive_runs": int(load_stats["tp"]),
                "false_positive_runs": int(load_stats["fp"]),
                "true_negative_runs": int(load_stats["tn"]),
                "false_negative_runs": int(load_stats["fn"]),
                "precision": float(load_precision),
                "recall": float(load_recall),
                "f1": float(load_f1),
                "specificity": float(load_specificity),
                "negative_predictive_value": float(load_npv),
                "balanced_precision": float(load_balanced_precision),
                "balanced_recall": float(load_balanced_recall),
            }
        run_flag_policy = (
            "Flag a run as anomalous if any "
            f"{score_average_window_size}-score sliding average exceeds the threshold."
        )
        paper_metrics = {
            "threshold_source": threshold_source,
            "score_average_window_size": int(score_average_window_size),
            "threshold_stddev_multiplier": float(threshold_stddev_multiplier),
            "run_flag_policy": run_flag_policy,
            "validation_eval_score_count": int(validation_eval_scores.shape[0]),
            "tokenizer_train_eval_score_count": int(
                tokenizer_train_eval_scores_for_threshold.shape[0]
            ),
            "threshold_fit_eval_score_count": int(threshold_fit_eval_scores.shape[0]),
            "threshold_fit_sliding_average_count": int(
                threshold_fit_eval_averages.shape[0]
            ),
            "threshold_fit_sliding_average_mean": float(threshold_fit_eval_mean),
            "threshold_fit_sliding_average_std": float(threshold_fit_eval_std),
            "threshold_fit_sliding_average_max": float(threshold_fit_eval_max),
            "validation_sliding_average_count": int(
                threshold_fit_eval_averages.shape[0]
            ),
            "validation_sliding_average_mean": float(threshold_fit_eval_mean),
            "validation_sliding_average_std": float(threshold_fit_eval_std),
            "validation_sliding_average_max": float(threshold_fit_eval_max),
            "threshold": float(threshold),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "specificity": float(specificity),
            "negative_predictive_value": float(npv),
            "balanced_precision": float(balanced_precision),
            "balanced_recall": float(balanced_recall),
        }
        (state_dir / "motor_paper_metrics.json").write_text(
            json.dumps(paper_metrics, indent=2), encoding="utf-8"
        )
        run_flags = [
            {
                "file_stem": str(item["file_stem"]),
                "channel": str(item["channel"]),
                "load_key": str(item["load_key"]),
                "fault_class": str(item["fault_class"]),
                "run_id": int(item["run_id"]),
                "predicted_flag": str(item["predicted_run_label"]),
                "expected_flag": str(item["expected_run_label"]),
            }
            for item in per_run_summary
        ]
        (state_dir / "motor_run_flags.json").write_text(
            json.dumps(run_flags, indent=2), encoding="utf-8"
        )
        motor_run_hit_summary = {
            "threshold_source": threshold_source,
            "score_average_window_size": int(score_average_window_size),
            "threshold_stddev_multiplier": float(threshold_stddev_multiplier),
            "run_flag_policy": run_flag_policy,
            "validation_eval_mean": float(threshold_fit_eval_mean),
            "validation_eval_std": float(threshold_fit_eval_std),
            "validation_eval_max": float(threshold_fit_eval_max),
            "validation_eval_score_count": int(validation_eval_scores.shape[0]),
            "tokenizer_train_eval_score_count": int(
                tokenizer_train_eval_scores_for_threshold.shape[0]
            ),
            "threshold_fit_eval_score_count": int(threshold_fit_eval_scores.shape[0]),
            "validation_sliding_average_count": int(
                threshold_fit_eval_averages.shape[0]
            ),
            "validation_sliding_average_mean": float(threshold_fit_eval_mean),
            "validation_sliding_average_std": float(threshold_fit_eval_std),
            "validation_sliding_average_max": float(threshold_fit_eval_max),
            "threshold_fit_sliding_average_count": int(
                threshold_fit_eval_averages.shape[0]
            ),
            "threshold_fit_sliding_average_mean": float(threshold_fit_eval_mean),
            "threshold_fit_sliding_average_std": float(threshold_fit_eval_std),
            "threshold_fit_sliding_average_max": float(threshold_fit_eval_max),
            "threshold": float(threshold),
            "total_runs": int(len(per_run_summary)),
            "true_positive_runs": int(run_tp),
            "false_positive_runs": int(run_fp),
            "true_negative_runs": int(run_tn),
            "false_negative_runs": int(run_fn),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "specificity": float(specificity),
            "negative_predictive_value": float(npv),
            "balanced_precision": float(balanced_precision),
            "balanced_recall": float(balanced_recall),
            "run_hits": int(total_run_hits),
            "run_hit_rate": run_hit_rate,
            "healthy_runs": int(healthy_run_total),
            "healthy_run_hits": int(healthy_run_hits),
            "healthy_hit_rate": float(healthy_run_hits / max(healthy_run_total, 1)),
            "broken_runs": int(broken_run_total),
            "broken_run_hits": int(broken_run_hits),
            "broken_hit_rate": float(broken_run_hits / max(broken_run_total, 1)),
            "per_load": per_load_metrics,
        }
        (state_dir / "motor_run_hit_summary.json").write_text(
            json.dumps(motor_run_hit_summary, indent=2), encoding="utf-8"
        )
        motor_eval_summary = {
            "threshold_source": threshold_source,
            "score_average_window_size": int(score_average_window_size),
            "threshold_stddev_multiplier": float(threshold_stddev_multiplier),
            "run_flag_policy": run_flag_policy,
            "validation_eval_mean": float(threshold_fit_eval_mean),
            "validation_eval_std": float(threshold_fit_eval_std),
            "validation_eval_max": float(threshold_fit_eval_max),
            "validation_eval_score_count": int(validation_eval_scores.shape[0]),
            "tokenizer_train_eval_score_count": int(
                tokenizer_train_eval_scores_for_threshold.shape[0]
            ),
            "threshold_fit_eval_score_count": int(threshold_fit_eval_scores.shape[0]),
            "validation_sliding_average_count": int(
                threshold_fit_eval_averages.shape[0]
            ),
            "validation_sliding_average_mean": float(threshold_fit_eval_mean),
            "validation_sliding_average_std": float(threshold_fit_eval_std),
            "validation_sliding_average_max": float(threshold_fit_eval_max),
            "threshold_fit_sliding_average_count": int(
                threshold_fit_eval_averages.shape[0]
            ),
            "threshold_fit_sliding_average_mean": float(threshold_fit_eval_mean),
            "threshold_fit_sliding_average_std": float(threshold_fit_eval_std),
            "threshold_fit_sliding_average_max": float(threshold_fit_eval_max),
            "threshold": float(threshold),
            "anomaly_start_score": int(anomaly_start_score),
            "scores_count": int(scores.shape[0]),
            "true_positive_runs": int(run_tp),
            "false_positive_runs": int(run_fp),
            "true_negative_runs": int(run_tn),
            "false_negative_runs": int(run_fn),
            "run_hits": int(total_run_hits),
            "run_hit_rate": run_hit_rate,
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "specificity": float(specificity),
            "negative_predictive_value": float(npv),
            "balanced_precision": float(balanced_precision),
            "balanced_recall": float(balanced_recall),
            "per_load": per_load_metrics,
        }
        (state_dir / "motor_anomaly_summary.json").write_text(
            json.dumps(motor_eval_summary, indent=2), encoding="utf-8"
        )

        def _agg_record(name: str, counts: np.ndarray) -> dict[str, Any]:
            dist = _token_distribution_from_counts(counts)
            top_k = min(10, int(counts.shape[0]))
            top_ids = np.argsort(counts)[-top_k:][::-1] if top_k > 0 else np.array([])
            return {
                "name": name,
                "token_count": int(np.sum(counts, dtype=np.int64)),
                "used_token_count": int(np.count_nonzero(counts)),
                "counts": counts.astype(np.int64).tolist(),
                "distribution": dist.astype(np.float64).tolist(),
                "top_tokens": [
                    {
                        "token": int(tid),
                        "count": int(counts[int(tid)]),
                        "share": float(dist[int(tid)]),
                    }
                    for tid in top_ids
                ],
            }

        token_distribution_summary = {
            "per_run": per_run_token_distribution,
            "by_fault_group": {
                "healthy": _agg_record("healthy", by_fault_counts["healthy"]),
                "broken": _agg_record("broken", by_fault_counts["broken"]),
            },
            "by_load": {
                load_key: _agg_record(load_key, counts)
                for load_key, counts in sorted(by_load_counts.items())
            },
        }
        (state_dir / "token_distribution_summary.json").write_text(
            json.dumps(token_distribution_summary, indent=2), encoding="utf-8"
        )

        append_jsonl(
            diagnostics_path,
            "motor_anomaly_finished",
            duration_s=time.perf_counter() - anomaly_t0,
            anomaly_start_score=int(anomaly_start_score),
            threshold_source=threshold_source,
            score_average_window_size=int(score_average_window_size),
            threshold_stddev_multiplier=float(threshold_stddev_multiplier),
            run_flag_policy=run_flag_policy,
            validation_eval_mean=float(threshold_fit_eval_mean),
            validation_eval_std=float(threshold_fit_eval_std),
            validation_eval_max=float(threshold_fit_eval_max),
            validation_eval_score_count=int(validation_eval_scores.shape[0]),
            tokenizer_train_eval_score_count=int(
                tokenizer_train_eval_scores_for_threshold.shape[0]
            ),
            threshold_fit_eval_score_count=int(threshold_fit_eval_scores.shape[0]),
            validation_sliding_average_count=int(threshold_fit_eval_averages.shape[0]),
            threshold=float(threshold),
            true_positive_runs=int(run_tp),
            false_positive_runs=int(run_fp),
            true_negative_runs=int(run_tn),
            false_negative_runs=int(run_fn),
            precision=float(precision),
            recall=float(recall),
            f1=float(f1),
            specificity=float(specificity),
            negative_predictive_value=float(npv),
            balanced_precision=float(balanced_precision),
            balanced_recall=float(balanced_recall),
            per_load=per_load_metrics,
            paper_metrics_path=str(state_dir / "motor_paper_metrics.json"),
            run_flags_path=str(state_dir / "motor_run_flags.json"),
        )
        print(
            "[phase] finished anomaly analysis "
            f"precision={precision:.4f} recall={recall:.4f} f1={f1:.4f} "
            f"balanced_precision={balanced_precision:.4f} "
            f"balanced_recall={balanced_recall:.4f}"
        )
        for load_key in sorted(per_load_metrics):
            load_summary = per_load_metrics[load_key]
            print(
                "[phase] anomaly analysis per-load "
                f"load={load_key} precision={float(load_summary['precision']):.4f} "
                f"recall={float(load_summary['recall']):.4f} "
                f"f1={float(load_summary['f1']):.4f} "
                f"balanced_precision={float(load_summary['balanced_precision']):.4f} "
                f"balanced_recall={float(load_summary['balanced_recall']):.4f}"
            )

        append_jsonl(
            diagnostics_path,
            "motor_run_eval_finished",
            run_count=len(per_run_summary),
            run_hits=int(total_run_hits),
            run_hit_rate=run_hit_rate,
            true_positive_runs=int(run_tp),
            false_positive_runs=int(run_fp),
            true_negative_runs=int(run_tn),
            false_negative_runs=int(run_fn),
            precision=float(precision),
            recall=float(recall),
            f1=float(f1),
            specificity=float(specificity),
            negative_predictive_value=float(npv),
            balanced_precision=float(balanced_precision),
            balanced_recall=float(balanced_recall),
            per_load=per_load_metrics,
            healthy_runs=int(healthy_run_total),
            healthy_run_hits=int(healthy_run_hits),
            broken_runs=int(broken_run_total),
            broken_run_hits=int(broken_run_hits),
            eval_dir=str(run_eval_dir),
            sliding_average_dir=str(run_sliding_dir),
            plot_dir=str(run_plot_dir),
            token_dir=str(run_token_dir),
            token_distribution_summary_path=str(
                state_dir / "token_distribution_summary.json"
            ),
            anomaly_summary_path=str(state_dir / "motor_anomaly_summary.json"),
            summary_path=str(state_dir / "motor_run_eval_summary.json"),
            run_hit_summary_path=str(state_dir / "motor_run_hit_summary.json"),
            paper_metrics_path=str(state_dir / "motor_paper_metrics.json"),
            run_flags_path=str(state_dir / "motor_run_flags.json"),
        )

    summary = {
        "config": str(config_path),
        "tokenizer": vq.tokenizer,
        "weights": str(weights_dst),
        "prepare_cache_only": bool(prepare_cache_only),
        "tokenizer_series_len": int(tokenizer_series.shape[0]),
        "transformer_train_series_len": int(transformer_train_series.shape[0]),
        "transformer_val_series_len": int(transformer_val_series.shape[0]),
        "healthy_test_series_len": int(healthy_test_series.shape[0]),
        "selected_loads": selected_loads,
        "selected_runs": selected_runs,
        "fault_class": options.dataset.fault_class,
        "channel": options.dataset.channel,
        "normalize": options.dataset.normalize,
        "normalization_min": normalization_min,
        "normalization_max": normalization_max,
        "run_duration_s": run_duration,
        "decimation_factor": decimation_factor,
        "startup_trim_samples": trim_start_samples,
        "lowpass_cutoff_hz": lowpass_cutoff_hz,
        "sampling_rate_hz": sampling_rate_hz,
        "post_cutoff_duration_s": post_cutoff_duration_s,
        "window_duration_ms": float(options.dataset.window_duration_ms),
        "hop_ms": float(options.dataset.hop_ms),
        "timeslices": int(options.dataset.timeslices),
        "eval_sliding_window_size": int(options.dataset.eval_sliding_window_size),
        "eval_sliding_stddev_multiplier": float(
            options.dataset.eval_sliding_stddev_multiplier
        ),
        "samples_per_timeslice": int(samples_per_timeslice),
        "actual_window_duration_ms": float(actual_window_duration_ms),
        "actual_hop_ms": float(actual_hop_ms),
        "window_size": int(effective_window_size),
        "token_stride": int(token_stride),
        "training_stride": int(training_stride),
        "tokenizer_batch_size": vq_effective.tokenizer_batch_size,
        "tokenizer_learning_rate": vq_effective.tokenizer_learning_rate,
        "tokenizer_runs": tokenizer_runs,
        "transformer_train_runs": transformer_train_runs,
        "transformer_val_runs": transformer_val_runs,
        "healthy_test_runs": healthy_test_runs,
        "anomaly_fault_classes": anomaly_fault_classes,
        "train_tokens_path": str(train_tokens_path),
        "transformer_val_tokens_path": str(transformer_val_tokens_path),
        "eval_tokens_path": str(eval_tokens_path),
        "eval_scores_path": str(eval_scores_path),
        "eval_labels_path": str(eval_labels_path),
        "eval_true_labels_path": str(eval_true_labels_path),
        "anomaly_weights_path": str(anomaly_weights_path),
        "per_run_eval_dir": str(options.data_dir / "eval_runs"),
        "per_run_sliding_average_dir": str(
            options.data_dir / "eval_run_sliding_averages"
        ),
        "per_run_plot_dir": str(options.data_dir / "eval_plots"),
        "per_run_token_dir": str(options.data_dir / "eval_run_tokens"),
        "anomaly_summary_path": str(state_dir / "motor_anomaly_summary.json"),
        "run_hit_summary_path": str(state_dir / "motor_run_hit_summary.json"),
        "paper_metrics_path": str(state_dir / "motor_paper_metrics.json"),
        "run_flags_path": str(state_dir / "motor_run_flags.json"),
        "token_distribution_summary_path": str(
            state_dir / "token_distribution_summary.json"
        ),
        "sampling_rate_report_path": str(
            options.data_dir / "sampling_rate_by_signal.json"
        ),
    }
    (state_dir / "vqvae_train_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    append_jsonl(
        diagnostics_path,
        "motor_train_end",
        summary_path=str(state_dir / "vqvae_train_summary.json"),
    )
    print(f"[phase] completed experiment {options.name}")
    print(f"trained_vqvae: {config_path.name} -> {weights_dst}")


def train_one(
    config_path: Path,
    retrain_models: bool,
    prepare_cache_only: bool,
    per_signal_models: bool,
    eval_only: bool,
    force_reeval: bool,
) -> None:
    options = load_motor_experiment(config_path)

    if not per_signal_models:
        _train_one_with_options(
            config_path=config_path,
            options=options,
            retrain_models=retrain_models,
            prepare_cache_only=prepare_cache_only,
            eval_only=eval_only,
            force_reeval=force_reeval,
        )
        return

    adapter = MatlabMotorDatasetAdapter(
        spec_path=Path(options.dataset.spec_path),
        selected_channels=[],
    )
    channels = adapter.monitored_channels
    if not channels:
        raise ValueError("No monitored channels found in mapping spec")

    def _per_signal_suffix() -> str:
        tokenizer = str(getattr(options.vqvae_options, "tokenizer", "")).strip().lower()
        mapper = (
            str(getattr(options.vqvae_options, "window_mapper", "")).strip().lower()
        )
        if tokenizer in {"sax", "bucket"}:
            return tokenizer
        if mapper == "cdf_image":
            return "cdf"
        if mapper == "spectrogram":
            return "spectrogram"
        if mapper == "mean_std":
            return "mean_std"
        if mapper == "raw":
            return "raw"
        return mapper or tokenizer or "signal"

    base_name = options.name
    base_dir = Path(str(options.experiment_dir)) / base_name
    suffix = _per_signal_suffix()
    print(
        "[phase] per-signal mode enabled "
        f"base_experiment={base_name} channels={channels}"
    )
    for channel in channels:
        channel_options = copy.deepcopy(options)
        channel_options.dataset.channel = channel
        channel_options.experiment_dir = str(base_dir)
        channel_options.name = f"{channel.lower()}_{suffix}"
        print(
            "[phase] starting per-signal run "
            f"channel={channel} experiment={channel_options.name}"
        )
        _train_one_with_options(
            config_path=config_path,
            options=channel_options,
            retrain_models=retrain_models,
            prepare_cache_only=prepare_cache_only,
            eval_only=eval_only,
            force_reeval=force_reeval,
        )


def run_single_experiment(
    config_path: Path,
    gpu_slot_id: int,
    retrain_models: bool,
    prepare_cache_only: bool,
    per_signal_models: bool,
    eval_only: bool,
    force_reeval: bool,
) -> str | None:
    import tensorflow as tf

    try:
        gpus = tf.config.list_logical_devices("GPU")
        if gpus:
            gpu_id = gpu_slot_id % len(gpus)
            with tf.device(gpus[gpu_id].name):
                train_one(
                    config_path=config_path,
                    retrain_models=retrain_models,
                    prepare_cache_only=prepare_cache_only,
                    per_signal_models=per_signal_models,
                    eval_only=eval_only,
                    force_reeval=force_reeval,
                )
        else:
            train_one(
                config_path=config_path,
                retrain_models=retrain_models,
                prepare_cache_only=prepare_cache_only,
                per_signal_models=per_signal_models,
                eval_only=eval_only,
                force_reeval=force_reeval,
            )
    except KeyboardInterrupt:
        raise
    except Exception:
        return traceback.format_exc()
    return None


def single_cpu_run(
    config_paths: list[Path],
    retrain_models: bool,
    prepare_cache_only: bool,
    per_signal_models: bool,
    eval_only: bool,
    force_reeval: bool,
) -> None:
    for gpu_slot_id, config_path in enumerate(tqdm.tqdm(config_paths)):
        error = run_single_experiment(
            config_path=config_path,
            gpu_slot_id=gpu_slot_id,
            retrain_models=retrain_models,
            prepare_cache_only=prepare_cache_only,
            per_signal_models=per_signal_models,
            eval_only=eval_only,
            force_reeval=force_reeval,
        )
        if error:
            print(error)


def concurrent_run(
    config_paths: list[Path],
    retrain_models: bool,
    parallel_experiments: int,
    prepare_cache_only: bool,
    per_signal_models: bool,
    eval_only: bool,
    force_reeval: bool,
) -> None:
    total_tasks = len(config_paths)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=parallel_experiments
    ) as executor:
        future_to_cfg = {
            executor.submit(
                run_single_experiment,
                config_path,
                gpu_slot_id,
                retrain_models,
                prepare_cache_only,
                per_signal_models,
                eval_only,
                force_reeval,
            ): config_path
            for gpu_slot_id, config_path in enumerate(config_paths)
        }

        try:
            for future in tqdm.tqdm(
                concurrent.futures.as_completed(future_to_cfg),
                total=total_tasks,
            ):
                error = future.result()
                if error:
                    print(error)
        except KeyboardInterrupt:
            executor.shutdown(wait=False, cancel_futures=True)
            raise


def main() -> None:
    args = parse_args()
    config_paths = sorted(resolve_paths(args.paths), key=str)
    if args.parallel_experiments == 1:
        single_cpu_run(
            config_paths,
            retrain_models=args.retrain_models,
            prepare_cache_only=args.prepare_cache_only,
            per_signal_models=args.per_signal_models,
            eval_only=args.eval_only,
            force_reeval=args.force_reeval,
        )
    else:
        concurrent_run(
            config_paths,
            retrain_models=args.retrain_models,
            parallel_experiments=args.parallel_experiments,
            prepare_cache_only=args.prepare_cache_only,
            per_signal_models=args.per_signal_models,
            eval_only=args.eval_only,
            force_reeval=args.force_reeval,
        )


if __name__ == "__main__":

    main()
