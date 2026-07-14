from pathlib import Path

import numpy as np
import tqdm

from .anomaly_detection import build_model, eval
from . import ucr
from .config import *

type ExperimentName = str
type DatasetName = str
type MetricName = str


def _anomaly_window_bounds(
    options: ExperimentOptions, score_count: int
) -> tuple[int, int, int]:
    ds = ucr.find_dataset(dataset_id=options.dataset_id)
    window_size = options.vqvae_options.window_size
    a_start = max(ds.training_end, ds.anomaly_start)
    a_end = min(score_count, ds.anomaly_end + window_size)
    return a_start, a_end, a_end - a_start


def _snr_from_scores(options: ExperimentOptions, scores_np: np.ndarray) -> float:
    a_start, a_end, a_len = _anomaly_window_bounds(options, scores_np.shape[0])

    noise_power = (
        sum(scores_np[i - a_len : i].sum() for i in range(a_len, a_start))
        + sum(
            scores_np[i - a_len : i].sum()
            for i in range(a_end + a_len, scores_np.shape[0])
        )
    ) / max(
        1.0,
        max(0.0, a_start - a_len) + max(0.0, scores_np.shape[0] - (a_end + a_len)),
    ) + 1e-6

    signal_power = scores_np[a_start:a_end].sum() + 1e-6
    snr_db = 10 * np.log10(signal_power / noise_power)
    return float(snr_db)


def snr(options: ExperimentOptions) -> float:
    scores_np = options.load_data("eval.csv", "float32")
    return _snr_from_scores(options, scores_np)


def _window_scores_and_labels(
    options: ExperimentOptions,
) -> tuple[np.ndarray, np.ndarray]:
    scores_np = options.load_data("eval.csv", "float32")
    a_start, a_end, _ = _anomaly_window_bounds(options, scores_np.shape[0])

    labels = np.zeros(scores_np.shape[0], dtype=np.bool_)
    labels[a_start:a_end] = True
    return scores_np, labels


def _training_scores(options: ExperimentOptions) -> np.ndarray:
    train_eval_path = options.custom_state / "train_eval.csv"
    if train_eval_path.exists():
        return np.loadtxt(train_eval_path, dtype="float32")

    model = build_model(options.transformer_options)
    model.load_weights(str(options.anomaly_weights_path))
    train_scores = eval(options.train_tokens_path, options, model=model, batch_sz=1024)
    np.savetxt(train_eval_path, train_scores, delimiter=",")
    return train_scores


def _confusion_counts(
    options: ExperimentOptions,
    scores_np: np.ndarray,
    labels: np.ndarray,
    chillness: float = 3.0,
) -> tuple[int, int, int]:
    train_scores = _training_scores(options)
    threshold = float(train_scores.mean() + chillness * train_scores.std())
    predicted = scores_np > threshold

    tp = int(np.count_nonzero(predicted & labels))
    fp = int(np.count_nonzero(predicted & ~labels))
    fn = int(np.count_nonzero(~predicted & labels))
    return tp, fp, fn


def metric_values(
    options: ExperimentOptions, chillness: float = 3.0
) -> dict[MetricName, float]:
    scores_np, labels = _window_scores_and_labels(options)
    tp, fp, fn = _confusion_counts(options, scores_np, labels, chillness)
    precision = tp / max(tp + fp, 1)
    recall_value = tp / max(tp + fn, 1)
    f1_value = (2.0 * precision * recall_value) / max(precision + recall_value, 1e-12)
    return {
        "snr": _snr_from_scores(options, scores_np),
        "recall": float(recall_value),
        "f1": float(f1_value),
    }


def recall(options: ExperimentOptions, chillness: float = 3.0) -> float:
    return metric_values(options, chillness)["recall"]


def f1(options: ExperimentOptions, chillness: float = 3.0) -> float:
    return metric_values(options, chillness)["f1"]


def combine_stats_snr(experiments: list[Path], datasets: list[ucr.Dataset]):
    res: dict[ExperimentName, dict[DatasetName, float]] = dict()
    for experiment in tqdm.tqdm(experiments, desc="generate stats", leave=False):
        exp_res: dict[DatasetName, float] = dict()
        exp_name: str | None = None
        for dataset in datasets:
            try:
                exp_options = load_experiment(experiment, dataset_id=dataset.ds_id)
                exp_name = exp_options.name
                exp_res[dataset.title] = snr(exp_options)
            except:
                pass
        if exp_name is not None:
            res[exp_name] = exp_res
    return res

def combine_stats_f1(experiments: list[Path], datasets: list[ucr.Dataset]):
    res: dict[ExperimentName, dict[DatasetName, float]] = dict()
    for experiment in tqdm.tqdm(experiments, desc="generate stats", leave=False):
        exp_res: dict[DatasetName, float] = dict()
        exp_name: str | None = None
        for dataset in datasets:
            try:
                exp_options = load_experiment(experiment, dataset_id=dataset.ds_id)
                exp_name = exp_options.name
                exp_res[dataset.title] = f1(exp_options)
            except:
                pass
        if exp_name is not None:
            res[exp_name] = exp_res
    return res

def combine_stats_recall(experiments: list[Path], datasets: list[ucr.Dataset]):
    res: dict[ExperimentName, dict[DatasetName, float]] = dict()
    for experiment in tqdm.tqdm(experiments, desc="generate stats", leave=False):
        exp_res: dict[DatasetName, float] = dict()
        exp_name: str | None = None
        for dataset in datasets:
            try:
                exp_options = load_experiment(experiment, dataset_id=dataset.ds_id)
                exp_name = exp_options.name
                exp_res[dataset.title] = recall(exp_options)
            except:
                pass
        if exp_name is not None:
            res[exp_name] = exp_res
    return res
