import argparse
import concurrent.futures
import csv
import glob
import os
import traceback
from itertools import product
from pathlib import Path

import tqdm

from . import ucr
from .config import get_used_datasets, get_unfiltered_datasets
from .config import load_experiment as load_config
from .experiment import run
from .stats import (
    DatasetName,
    ExperimentName,
    combine_stats_f1,
    combine_stats_recall,
    combine_stats_snr,
)


def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Run tokenization, anomaly detection, and reporting for one or more "
            "experiment config files."
        )
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Experiment paths or glob patterns (supports ~ and wildcards).",
    )
    parser.add_argument(
        "-j",
        "--parallel-experiments",
        type=int,
        default=max(1, os.cpu_count() or 1),
        help=("Number of experiments to run in parallel. " "Defaults to CPU count."),
    )
    parser.add_argument(
        "-r",
        "--retrain-models",
        action="store_true",
        help=("Retrain models if present"),
    )
    parser.add_argument(
        "-a",
        "--reassess",
        action="store_true",
        help=("Re-run assessment if present"),
    )
    parser.add_argument(
        "--scores-csv-destination",
        type=Path,
        default=Path("scores"),
        help="Destination path for combined scores CSV output.",
    )
    parser.add_argument(
        "--overview-plot-destination",
        type=Path,
        default=Path("overview"),
        help="Destination path for overview plot image output.",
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


def run_single_experiment(
    base_dir: Path, dataset_id: int, reassess: bool, retrain_models: bool
) -> str | None:
    import tensorflow as tf

    gpus = tf.config.list_logical_devices("GPU")
    gpu_id = dataset_id % len(gpus)
    # print("RUN on", gpus[gpu_id].name)
    with tf.device(gpus[gpu_id].name):
        try:
            experiment_options = load_config(base_dir, dataset_id)
            run(
                experiment_options,
                reassess=reassess,
                retrain_models=retrain_models,
            )
        except KeyboardInterrupt:
            raise
        except Exception:
            return traceback.format_exc()
        return None


DS_FILTER = {
    "UCR_Anomaly_DISTORTEDECG3",
    "UCR_Anomaly_DISTORTEDECG4",
    "UCR_Anomaly_DISTORTEDECG3",
    "UCR_Anomaly_DISTORTEDs20101mML2",
    "UCR_Anomaly_DISTORTEDltstdbs30791AS",
    "UCR_Anomaly_DISTORTEDltstdbs30791AI",
    "UCR_Anomaly_DISTORTEDECG1",
    "UCR_Anomaly_DISTORTEDTkeepThirdMARS",
    "UCR_Anomaly_DISTORTEDapneaecg3",
    "UCR_Anomaly_DISTORTEDapneaecg2",
    "UCR_Anomaly_DISTORTEDsddb49",
    "UCR_Anomaly_DISTORTED1sddb40",
    "UCR_Anomaly_DISTORTEDresperation9",
    "UCR_Anomaly_DISTORTED3sddb40",
    "UCR_Anomaly_DISTORTEDECG4",
    "UCR_Anomaly_DISTORTEDs20101m",
    "UCR_Anomaly_DISTORTEDBIDMC1",
    "UCR_Anomaly_DISTORTED2sddb40",
    "UCR_Anomaly_DISTORTEDLab2Cmac011215EPG4",
    "UCR_Anomaly_DISTORTEDInternalBleeding20",
}


def plot_overview(
    destination: Path, stats: dict[ExperimentName, dict[DatasetName, float]]
):
    import itertools

    import matplotlib.pyplot as plt
    import numpy as np

    plt.figure(figsize=(32, 8))
    plt.title("Experiment Results")
    dataset_names = list(
        set(itertools.chain(*(ds.keys() for (_, ds) in stats.items())))
    )
    dataset_names = sorted(dataset_names)

    x = np.arange(len(dataset_names))  # the label locations
    width = 1 / (4 + len(stats))  # the width of the bars
    multiplier = 0

    fig, ax = plt.subplots(layout="constrained")
    fig.set_figheight(10)
    fig.set_figwidth(30)

    ax.hlines(
        [3.0, 0.0],
        -1,
        len(dataset_names) + 1,
        linestyles=["-.", "solid"],  # type: ignore
        linewidth=1,
    )

    for exp_name, scores in stats.items():
        scores_flat = [max(-1, scores.get(ds_name, -0.0)) for ds_name in dataset_names]
        offset = width * multiplier
        ax.bar(x + offset, scores_flat, width, label=exp_name)
        multiplier += 1

    # Add some text for labels, title and custom x-axis tick labels, etc.
    ax.set_ylabel("SnR [dB]")
    ax.set_title("SnR for dataset / exp")
    ax.set_xticks(x + width, dataset_names)
    plt.xticks(rotation=90)
    ax.legend(ncols=1)
    ax.set_ylim(-1, 12.0)
    ax.set_xlim(-1, len(dataset_names) + 1)
    plt.savefig(destination, dpi=120)
    plt.close()

    # plt.show()


def single_cpu_run(experiment_configs, datasets, reassess, retrain_models):
    for base_dir in tqdm.tqdm(experiment_configs):
        for dataset in datasets:
            error = run_single_experiment(
                base_dir,
                dataset.ds_id,
                reassess=reassess,
                retrain_models=retrain_models,
            )
            if error:
                print(error)


def concurrent_run(
    experiment_configs,
    datasets,
    reassess,
    retrain_models,
    parallel_experiments,
):
    total_tasks = len(experiment_configs) * len(datasets)
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=parallel_experiments
    ) as executor:
        future_to_task = {
            executor.submit(
                run_single_experiment,
                base_dir,
                dataset.ds_id,
                reassess,
                retrain_models,
            ): (
                base_dir,
                dataset.ds_id,
                reassess,
                retrain_models,
            )
            for base_dir, dataset in product(experiment_configs, datasets)
        }

        try:
            for future in tqdm.tqdm(
                concurrent.futures.as_completed(future_to_task),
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
    experiment_configs = sorted(resolve_paths(args.paths), key=str)
    datasets = get_used_datasets()

    if args.parallel_experiments == 1:
        single_cpu_run(experiment_configs, datasets, args.reassess, args.retrain_models)
    else:
        concurrent_run(
            experiment_configs,
            datasets,
            args.reassess,
            args.retrain_models,
            args.parallel_experiments,
        )
    # ---------------------SNR-------------------------------
    stats = combine_stats_snr(experiments=experiment_configs, datasets=datasets)
    snr_scores_list = list()
    for exp_name, scores in stats.items():
        row = dict()
        row["experiment_name"] = exp_name
        row.update(scores)
        snr_scores_list.append(row)
    scores_csv_destination = args.scores_csv_destination
    snr_fieldnames = ["experiment_name"] + sorted(
        set(k for row in snr_scores_list for k in row if k != "experiment_name")
    )
    with open(scores_csv_destination / "snr.csv", "wt") as out_f:
        writer = csv.DictWriter(
            out_f, fieldnames=snr_fieldnames, lineterminator="\n", restval=""
        )
        writer.writeheader()
        writer.writerows(snr_scores_list)
    snr_overview_plot_destination = args.overview_plot_destination / "snr_overview.png"
    plot_overview(snr_overview_plot_destination, stats)

    # ---------------------F1-------------------------------
    stats = combine_stats_f1(experiments=experiment_configs, datasets=datasets)
    f1_scores_list = list()
    for exp_name, scores in stats.items():
        row = dict()
        row["experiment_name"] = exp_name
        row.update(scores)
        f1_scores_list.append(row)
    scores_csv_destination = args.scores_csv_destination
    f1_fieldnames = ["experiment_name"] + sorted(
        set(k for row in f1_scores_list for k in row if k != "experiment_name")
    )
    with open(scores_csv_destination / "f1.csv", "wt") as out_f:
        writer = csv.DictWriter(
            out_f, fieldnames=f1_fieldnames, lineterminator="\n", restval=""
        )
        writer.writeheader()
        writer.writerows(f1_scores_list)
    f1_overview_plot_destination = args.overview_plot_destination / "f1_overview.png"
    plot_overview(f1_overview_plot_destination, stats)

    # ---------------------Recall-------------------------------
    stats = combine_stats_recall(experiments=experiment_configs, datasets=datasets)
    recall_scores_list = list()
    for exp_name, scores in stats.items():
        row = dict()
        row["experiment_name"] = exp_name
        row.update(scores)
        recall_scores_list.append(row)
    scores_csv_destination = args.scores_csv_destination
    recall_fieldnames = ["experiment_name"] + sorted(
        set(k for row in recall_scores_list for k in row if k != "experiment_name")
    )
    with open(scores_csv_destination / "recall.csv", "wt") as out_f:
        writer = csv.DictWriter(
            out_f, fieldnames=recall_fieldnames, lineterminator="\n", restval=""
        )
        writer.writeheader()
        writer.writerows(recall_scores_list)
    recall_overview_plot_destination = (
        args.overview_plot_destination / "recall_overview.png"
    )
    plot_overview(recall_overview_plot_destination, stats)


if __name__ == "__main__":
    main()
