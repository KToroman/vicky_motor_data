import json
import os
import pathlib
from typing import Literal

import attrs
import cattrs

from ..tokenizer.options import VQVAEParams
from .common import TransformerOptions

type FaultClass = Literal["healthy", "1b", "2b", "3b", "4b"]


@attrs.define
class MotorDatasetOptions:
    spec_path: str
    fault_class: FaultClass
    channel: str
    load_keys: list[str] = attrs.field(factory=list)
    run_ids: list[int] = attrs.field(factory=list)
    normalize: bool = True
    decimation_factor_by_signal: dict[str, int] = attrs.field(factory=dict)
    run_duration: float = 18.0
    startup_trim_samples: int = 0
    lowpass_cutoff_hz: float | None = None
    window_duration_ms: float = 50.0
    hop_ms: float = 5.0
    timeslices: int = 128
    # Legacy field (kept for backward compatibility; not used by motor split logic).
    healthy_train_ratio: float = 0.7
    tokenizer_run_count: int = 3
    transformer_train_run_count: int = 5
    transformer_val_run_count: int = 1
    healthy_test_run_count: int = 1
    tokenizer_validation_split: float = 0.2
    split_seed: int = 42
    anomaly_fault_classes: list[FaultClass] = attrs.field(
        factory=lambda: ["1b", "2b", "3b", "4b"]
    )
    anomaly_threshold_quantile: float = 0.995
    anomaly_threshold_stddev_multiplier: float = 2.5
    eval_sliding_window_size: int = 1
    eval_sliding_stddev_multiplier: float = 3.5
    anomaly_threshold_train_max_multiplier: float = 1.5
    anomaly_threshold_manual: float | None = None


@attrs.define
class MotorExperimentOptions:
    experiment_dir: str
    name: str
    vqvae_options: VQVAEParams
    transformer_options: TransformerOptions
    dataset: MotorDatasetOptions

    @property
    def data_dir(self) -> pathlib.Path:
        dd = pathlib.Path(self.experiment_dir) / self.name
        os.makedirs(dd, exist_ok=True)
        return dd

    @property
    def extraction_dir(self) -> pathlib.Path:
        ed = self.data_dir / "extracted_runs"
        os.makedirs(ed, exist_ok=True)
        return ed


def load_motor_experiment(path: pathlib.Path) -> MotorExperimentOptions:
    raw = json.loads(path.read_text())

    # Allow optional wrapped shape for convenience.
    if isinstance(raw, dict) and "motor_experiment" in raw:
        raw = raw["motor_experiment"]

    if not isinstance(raw, dict):
        raise ValueError(
            f"Motor experiment config must be a JSON object, got {type(raw).__name__}"
        )

    # Friendly hint
    if {"version", "source", "class_struct_name", "load_keys"}.issubset(raw.keys()):
        raise ValueError(
            "This looks like a MATLAB mapping spec file, not a motor experiment config. "
            "Pass the motor experiment config JSON (e.g. experiments/motor_experiments/motor_experiment_template.json)."
        )

    required = {
        "experiment_dir",
        "name",
        "dataset",
        "vqvae_options",
        "transformer_options",
    }
    missing = sorted(required - set(raw.keys()))
    if missing:
        raise ValueError(
            "Invalid motor experiment config. Missing keys: "
            f"{missing}. Required keys: {sorted(required)}"
        )

    return cattrs.structure(raw, MotorExperimentOptions)


__all__ = [
    "FaultClass",
    "MotorDatasetOptions",
    "MotorExperimentOptions",
    "load_motor_experiment",
]
