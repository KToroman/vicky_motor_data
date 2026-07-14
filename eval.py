import sys

sys.path += ["./src"]

from pathlib import Path
import csv
import json

import attrs
import cattrs

from vicky import config, stats
import itertools
import matplotlib.pyplot as plt
import numpy as np

THESIS_DATA_DIR = Path("data_for_thesis")
THESIS_CONFIG_DIR = Path("experiments") / "thesis_generated"
THESIS_PLOT_DIR = Path("overview") / "thesis"
THESIS_SCORES_DIR = Path("scores") / "thesis"

THESIS_MASKED_DATA_DIR = Path("data_masked_thesis")
THESIS_MASKED_CONFIG_DIR = Path("experiments") / "thesis_masked_generated"
THESIS_MASKED_PLOT_DIR = Path("overview") / "thesis_masked"
THESIS_MASKED_SCORES_DIR = Path("scores") / "thesis_masked"

for output_dir in (
    THESIS_CONFIG_DIR,
    THESIS_PLOT_DIR,
    THESIS_SCORES_DIR,
    THESIS_MASKED_CONFIG_DIR,
    THESIS_MASKED_PLOT_DIR,
    THESIS_MASKED_SCORES_DIR,
):
    output_dir.mkdir(parents=True, exist_ok=True)

EXPERIMENT_CONFIG_MAP = {
    "Classic_MeanStd_H16_E08": Path(
        "experiments/recovered/classic_meanstd_h16_e08.json"
    ),
    "Classic_MeanStd_H32_E32": Path(
        "experiments/recovered/classic_meanstd_h32_e32.json"
    ),
    "Classic_Raw_H16_E08": Path("experiments/classic_raw_16_8.json"),
    "Classic_Raw_H32_E32": Path("experiments/classic_raw.json"),
    "Kmeans_CDF_K32_W256": Path("experiments/k_means_cdf.json"),
    "KMeans_Raw_H32_E32": Path("experiments/k_means_raw.json"),
    "Kmeans_STD_MEAN_K64_W256": Path("experiments/k_means_mean_std.json"),
    "Trivial_Raw_H32_E32": Path("experiments/trivial_raw.json"),
}

MASKED_EXPERIMENT_CONFIG_MAP = {
    "Classic_MeanStd_H32_E32_MaskEval_T004": Path(
        "experiments/thesis_masked/classic_mean_std_mask_eval.json"
    ),
    "Classic_Raw_H32_E32_MaskEval_T004": Path(
        "experiments/thesis_masked/classic_raw_mask_eval.json"
    ),
    "Kmeans_CDF_K32_W256_MaskEval_T004": Path(
        "experiments/thesis_masked/k_means_cdf_mask_eval.json"
    ),
    "Kmeans_STD_MEAN_K64_W256_MaskEval_T001": Path(
        "experiments/thesis_masked/k_means_mean_std_mask_eval.json"
    ),
    "KMeans_Raw_H32_E32_MaskEval_T004": Path(
        "experiments/thesis_masked/k_means_raw_mask_eval.json"
    ),
}

EXPERIMENT_CONFIG_MAP_MASKED = {}
datasets = config.get_used_datasets()

thesis_experiment_names = [
    experiment_name
    for experiment_name in EXPERIMENT_CONFIG_MAP
    if (THESIS_DATA_DIR / experiment_name).exists()
]


def write_thesis_configs() -> list[Path]:
    thesis_configs: list[Path] = []
    template_dataset_id = datasets[0].ds_id

    for experiment_name in thesis_experiment_names:
        template_path = EXPERIMENT_CONFIG_MAP[experiment_name]
        experiment = config.load_experiment(
            template_path, dataset_id=template_dataset_id
        )
        thesis_experiment = attrs.evolve(
            experiment,
            experiment_dir=str(THESIS_DATA_DIR),
            name=experiment_name,
        )
        thesis_config_path = THESIS_CONFIG_DIR / f"{experiment_name}.json"
        thesis_config_path.write_text(
            json.dumps(cattrs.unstructure(thesis_experiment), indent=4) + "\n"
        )
        thesis_configs.append(thesis_config_path)

    return thesis_configs


thesis_experiments = write_thesis_configs()
print("Using experiments:")
for thesis_experiment in thesis_experiments:
    print(" -", thesis_experiment.stem)

all_stats = {
    "snr": stats.combine_stats_snr(experiments=thesis_experiments, datasets=datasets),
    "recall": stats.combine_stats_recall(
        experiments=thesis_experiments, datasets=datasets
    ),
    "f1": stats.combine_stats_f1(experiments=thesis_experiments, datasets=datasets),
}

{
    metric_name: list(metric_stats.keys())
    for metric_name, metric_stats in all_stats.items()
}


plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 14,
        "axes.titlesize": 15,
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)

COLORS = [
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#56B4E9",
    "#CC79A7",
    "#F0E442",
    "#999999",
]

METRIC_CONFIG = {
    "snr": {
        "ylabel": "SNR [dB]",
        "title": "SNR per Dataset and Experiment",
        "ylim": (-1.0, 12.0),
        "guides": ([3.0, 0.0], ["-.", "solid"], ["#555555", "#222222"]),
        "floor": -1.0,
    },
    "recall": {
        "ylabel": "Recall",
        "title": "Recall per Dataset and Experiment",
        "ylim": (-0.05, 1.05),
        "guides": ([1.0, 0.0], [":", "solid"], ["#777777", "#222222"]),
        "floor": None,
    },
    "f1": {
        "ylabel": "F1 score",
        "title": "F1 per Dataset and Experiment",
        "ylim": (-0.05, 1.05),
        "guides": ([1.0, 0.0], [":", "solid"], ["#777777", "#222222"]),
        "floor": None,
    },
}

dataset_names = sorted(
    set(
        itertools.chain.from_iterable(
            scores.keys()
            for metric_stats in all_stats.values()
            for scores in metric_stats.values()
        )
    )
)

_common = "UCR_Anomaly_DISTORTED"


def _short(name: str) -> str:
    return name[len(_common) :] if name.startswith(_common) else name


ds_index = {name: i + 1 for i, name in enumerate(dataset_names)}
CHUNK_SIZE = 12
chunks = [
    dataset_names[i : i + CHUNK_SIZE] for i in range(0, len(dataset_names), CHUNK_SIZE)
]
n_rows = len(chunks)


def plot_metric(
    metric_name: str,
    metric_stats: dict[str, dict[str, float]],
    experiment_names: list[str] | None = None,
    plot_dir: Path | None = None,
) -> None:
    from matplotlib.gridspec import GridSpec
    from matplotlib.patches import Rectangle

    if experiment_names is None:
        experiment_names = thesis_experiment_names
    if plot_dir is None:
        plot_dir = THESIS_PLOT_DIR

    _dataset_names = sorted(
        set(
            itertools.chain.from_iterable(
                scores.keys() for scores in metric_stats.values()
            )
        )
    )
    _ds_index = {name: i + 1 for i, name in enumerate(_dataset_names)}
    _chunks = [
        _dataset_names[i : i + CHUNK_SIZE]
        for i in range(0, len(_dataset_names), CHUNK_SIZE)
    ]
    _n_rows = len(_chunks)

    cfg = METRIC_CONFIG[metric_name]
    ordered_metric_stats = {
        name: metric_stats[name] for name in experiment_names if name in metric_stats
    }
    n_exp = len(ordered_metric_stats)
    bar_width = 1 / (2 + max(n_exp, 1))

    fig = plt.figure(figsize=(16, 5.5 * max(_n_rows, 1)))
    gs = GridSpec(
        max(_n_rows, 1),
        2,
        figure=fig,
        width_ratios=[4, 1],
        hspace=0.55,
        wspace=0.3,
        left=0.06,
        right=0.98,
        top=0.94,
        bottom=0.06,
    )
    axes = [fig.add_subplot(gs[i, 0]) for i in range(max(_n_rows, 1))]
    ax_side = fig.add_subplot(gs[:, 1])
    ax_side.axis("off")

    # ── Bar charts ──────────────────────────────────────────────────────────
    guide_values, guide_styles, guide_colors = cfg["guides"]
    for ax, chunk in zip(axes, _chunks):
        x = np.arange(len(chunk))
        group_center = x + bar_width * (n_exp - 1) / 2
        ax.yaxis.grid(True, linestyle="--", linewidth=0.7, alpha=0.5, color="gray")
        ax.set_axisbelow(True)
        ax.hlines(
            guide_values,
            -0.5,
            len(chunk) - 0.5 + bar_width * n_exp,
            linestyles=guide_styles,
            linewidth=1.5,
            colors=guide_colors,
        )
        for i, (exp_name, scores) in enumerate(ordered_metric_stats.items()):
            scores_flat = [scores.get(ds_name, 0.0) for ds_name in chunk]
            if cfg["floor"] is not None:
                scores_flat = [max(cfg["floor"], s) for s in scores_flat]
            ax.bar(
                x + bar_width * i,
                scores_flat,
                bar_width,
                label=exp_name,
                color=COLORS[i % len(COLORS)],
                edgecolor="white",
                linewidth=0.4,
            )
        ax.set_xticks(group_center)
        ax.set_xticklabels([str(_ds_index[n]) for n in chunk], rotation=0)
        ax.set_xlabel("Dataset index", labelpad=6)
        ax.set_ylabel(cfg["ylabel"], labelpad=8)
        ax.set_ylim(*cfg["ylim"])
        ax.set_xlim(-0.5, len(chunk) - 0.5 + bar_width * n_exp)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_title(cfg["title"], pad=10)

    # ── Sidebar: experiment legend ───────────────────────────────────────────
    PATCH_W, PATCH_H, ROW_H = 0.18, 0.025, 0.052
    y = 0.97
    ax_side.text(
        0.0,
        y,
        "Experiment",
        fontsize=10,
        fontweight="bold",
        va="top",
        color="#222222",
        transform=ax_side.transAxes,
        clip_on=False,
    )
    y -= 0.045
    for i, exp_name in enumerate(ordered_metric_stats):
        ax_side.add_patch(
            Rectangle(
                (0.0, y - PATCH_H / 2),
                PATCH_W,
                PATCH_H,
                facecolor=COLORS[i % len(COLORS)],
                edgecolor="none",
                transform=ax_side.transAxes,
                clip_on=False,
            )
        )
        ax_side.text(
            PATCH_W + 0.05,
            y,
            exp_name,
            fontsize=8,
            va="center",
            color="#222222",
            transform=ax_side.transAxes,
            clip_on=False,
        )
        y -= ROW_H

    # ── Separator ────────────────────────────────────────────────────────────
    y -= 0.01
    ax_side.plot(
        [0.0, 1.0],
        [y, y],
        color="#cccccc",
        linewidth=0.8,
        transform=ax_side.transAxes,
        clip_on=False,
    )
    y -= 0.025

    # ── Sidebar: dataset index ───────────────────────────────────────────────
    ax_side.text(
        0.0,
        y,
        "Datasets",
        fontsize=10,
        fontweight="bold",
        va="top",
        color="#222222",
        transform=ax_side.transAxes,
        clip_on=False,
    )
    y -= 0.038
    n_items = max(len(_dataset_names), 1)
    y_step = max(0.018, (y - 0.01) / n_items)
    for idx, name in enumerate(_dataset_names):
        ax_side.text(
            0.0,
            y - idx * y_step,
            f"{idx + 1:2d}.  {_short(name)}",
            fontsize=7.5,
            va="top",
            color="#333333",
            transform=ax_side.transAxes,
            clip_on=False,
        )

    fig.savefig(plot_dir / f"{metric_name}_overview.png", dpi=300, bbox_inches="tight")
    fig.savefig(plot_dir / f"{metric_name}_overview.pdf", bbox_inches="tight")
    plt.show()


for metric_name in ("snr", "recall", "f1"):
    plot_metric(metric_name, all_stats[metric_name])

sorted(THESIS_PLOT_DIR.iterdir())

dataset_names = sorted(
    set(
        itertools.chain.from_iterable(
            scores.keys()
            for metric_stats in all_stats.values()
            for scores in metric_stats.values()
        )
    )
)


def export_metric_csv(
    metric_name: str, metric_stats: dict[str, dict[str, float]]
) -> Path:
    rows: list[dict[str, object]] = []
    for experiment_name in thesis_experiment_names:
        if experiment_name not in metric_stats:
            continue
        row: dict[str, object] = {"experiment_name": experiment_name}
        for dataset_name in dataset_names:
            row[dataset_name] = metric_stats[experiment_name].get(dataset_name, "")
        rows.append(row)

    destination = THESIS_SCORES_DIR / f"{metric_name}.csv"
    with open(destination, "wt") as out_f:
        writer = csv.DictWriter(
            out_f, fieldnames=list(rows[0].keys()), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    return destination


saved_csvs = {
    metric_name: export_metric_csv(metric_name, metric_stats)
    for metric_name, metric_stats in all_stats.items()
}

saved_csvs

# ============================================================
# Masked experiments
# ============================================================

masked_experiment_names = [
    experiment_name
    for experiment_name in MASKED_EXPERIMENT_CONFIG_MAP
    if (THESIS_MASKED_DATA_DIR / experiment_name).exists()
]


def write_masked_thesis_configs() -> list[Path]:
    masked_configs: list[Path] = []
    template_dataset_id = datasets[0].ds_id

    for experiment_name in masked_experiment_names:
        template_path = MASKED_EXPERIMENT_CONFIG_MAP[experiment_name]
        experiment = config.load_experiment(
            template_path, dataset_id=template_dataset_id
        )
        masked_experiment = attrs.evolve(
            experiment,
            experiment_dir=str(THESIS_MASKED_DATA_DIR),
            name=experiment_name,
        )
        masked_config_path = THESIS_MASKED_CONFIG_DIR / f"{experiment_name}.json"
        masked_config_path.write_text(
            json.dumps(cattrs.unstructure(masked_experiment), indent=4) + "\n"
        )
        masked_configs.append(masked_config_path)

    return masked_configs


masked_experiments = write_masked_thesis_configs()
print("Using masked experiments:")
for masked_experiment in masked_experiments:
    print(" -", masked_experiment.stem)

masked_all_stats = {
    "snr": stats.combine_stats_snr(experiments=masked_experiments, datasets=datasets),
    "recall": stats.combine_stats_recall(
        experiments=masked_experiments, datasets=datasets
    ),
    "f1": stats.combine_stats_f1(experiments=masked_experiments, datasets=datasets),
}

for metric_name in ("snr", "recall", "f1"):
    plot_metric(
        metric_name,
        masked_all_stats[metric_name],
        experiment_names=masked_experiment_names,
        plot_dir=THESIS_MASKED_PLOT_DIR,
    )

masked_dataset_names = sorted(
    set(
        itertools.chain.from_iterable(
            scores.keys()
            for metric_stats in masked_all_stats.values()
            for scores in metric_stats.values()
        )
    )
)


def export_masked_metric_csv(
    metric_name: str, metric_stats: dict[str, dict[str, float]]
) -> Path:
    rows: list[dict[str, object]] = []
    for experiment_name in masked_experiment_names:
        if experiment_name not in metric_stats:
            continue
        row: dict[str, object] = {"experiment_name": experiment_name}
        for dataset_name in masked_dataset_names:
            row[dataset_name] = metric_stats[experiment_name].get(dataset_name, "")
        rows.append(row)

    destination = THESIS_MASKED_SCORES_DIR / f"{metric_name}.csv"
    with open(destination, "wt") as out_f:
        writer = csv.DictWriter(
            out_f, fieldnames=list(rows[0].keys()), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    return destination


masked_saved_csvs = {
    metric_name: export_masked_metric_csv(metric_name, metric_stats)
    for metric_name, metric_stats in masked_all_stats.items()
}

masked_saved_csvs
