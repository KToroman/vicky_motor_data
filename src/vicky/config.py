"""Compatibility layer for legacy imports.

- tokenizer options: vicky.tokenizer.options
- UCR experiment config: vicky.experiments.ucr_experiment
- Motor experiment config: vicky.experiments.motor_experiment
"""

from .experiments.common import TransformerOptions
from .experiments.motor_experiment import (
    FaultClass,
    MotorDatasetOptions,
    MotorExperimentOptions,
    load_motor_experiment,
)
from .experiments.ucr_experiment import (
    DS_FILTER,
    UCRExperimentOptions,
    get_unfiltered_datasets,
    get_used_datasets,
    load_ucr_experiment,
)
from .tokenizer.options import MapperFunctionName, TokenizerID, VQVAEParams

# Legacy names kept for backward compatibility
ExperimentOptions = UCRExperimentOptions
load_experiment = load_ucr_experiment

__all__ = [
    "VQVAEParams",
    "MapperFunctionName",
    "TransformerOptions",
    "ExperimentOptions",
    "load_experiment",
    "TokenizerID",
    "DS_FILTER",
    "get_used_datasets",
    "get_unfiltered_datasets",
    "FaultClass",
    "MotorDatasetOptions",
    "MotorExperimentOptions",
    "load_motor_experiment",
]
