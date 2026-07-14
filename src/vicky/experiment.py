import os
from pathlib import Path

import numpy as np
import rich
from matplotlib import pyplot as plt

from . import ucr
from .anomaly_detection import load_data, run_anomaly_analysis, smooth
from .config import ExperimentOptions
from .tokenizer import get_tokenizer


def create_dataset_plot(options: ExperimentOptions):
    ucr_dataset: ucr.Dataset = ucr.find_dataset(options.dataset_id)

    try:
        plt.figure(figsize=(32, 8))
        plt.title("Raw Data")

        all_data = ucr.read_dataset(ucr_dataset, True)
        plt.ylim((0, 1.0))
        plt.xlim((0, all_data.shape[0]))
        plt.plot(all_data, label="raw_data")

        plt.savefig(Path(options.data_dir) / f"dataset.png", dpi=120)
    finally:
        plt.close()


def create_anomaly_plot(options: ExperimentOptions):
    ucr_dataset: ucr.Dataset = ucr.find_dataset(options.dataset_id)
    try:
        all_data = ucr.read_dataset(ucr_dataset, True)
        plt.figure(figsize=(32, 8))
        plt.title("Anomaly")
        data = options.load_data(options.report_path.name)

        data = smooth(data, options.transformer_options.max_sequence_length)
        plt.plot(data, label="anomaly")
        ylim = data.max(initial=1.0)

        plt.ylim((0, ylim))
        plt.xlim((0, all_data.shape[0]))

        plt.vlines(
            x=[
                ucr_dataset.anomaly_start,
                ucr_dataset.anomaly_end + options.vqvae_options.window_size,
                ucr_dataset.training_start,
                ucr_dataset.training_end,
                all_data.shape[0],
            ],
            ymin=-1e6,
            ymax=1e6,
            linewidth=2.0,
            color=["red", "red", "green", "green", "purple"],
            alpha=0.25,
        )
        plt.savefig(Path(options.data_dir) / f"anomaly.png", dpi=120)
    finally:
        plt.close()


def create_report(options: ExperimentOptions):
    create_dataset_plot(options)
    create_anomaly_plot(options)


def tokenize(
    experiment_options: ExperimentOptions, reassess: bool, retrain_models: bool
):
    if experiment_options.has_tokens() and not reassess:
        return
    tokenizer = get_tokenizer(experiment_options.vqvae_options.tokenizer)
    params = experiment_options.vqvae_options
    res = tokenizer.tokenize(experiment_options, retrain_models=retrain_models)
    np.savetxt(
        experiment_options.train_tokens_path,
        res.train_tokens,
        delimiter=",",
        fmt="%d",
    )
    np.savetxt(
        experiment_options.test_tokens_path,
        res.test_tokens,
        delimiter=",",
        fmt="%d",
    )

    tokens = res.test_tokens
    token_occurrences = np.bincount(tokens, minlength=params.vocabulary_size)
    used_tokens = np.flatnonzero(token_occurrences)
    if used_tokens.size == 0:
        print("token_frequency_summary: no tokens")
    else:
        print("token_frequency_summary:")
        for token_id in used_tokens:
            count = int(token_occurrences[token_id])
            print(
                f"  token={token_id} count={count} freq={count / tokens.shape[0]:.6f}"
            )


def run(
    experiment_options: ExperimentOptions, reassess: bool, retrain_models: bool
):
    os.makedirs(experiment_options.data_dir, exist_ok=True)
    tokenize(
        experiment_options, retrain_models=retrain_models, reassess=reassess
    )
    run_anomaly_analysis(
        data_src=experiment_options.train_tokens_path,
        eval_data_src=experiment_options.test_tokens_path,
        eval_dst=experiment_options.report_path,
        experiment_options=experiment_options,
        wpath=experiment_options.anomaly_weights_path,
        retrain_models=retrain_models,
        reassess=reassess,
    )
    create_report(experiment_options)
