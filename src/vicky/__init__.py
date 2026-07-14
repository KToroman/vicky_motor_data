"""Motor-dataset experiment package for the paper workflow.

The repository is organized around the motor experiment pipeline. The UCR
experiment helpers remain available for reference and
backward compatibility.
"""

from .config import ExperimentOptions, load_experiment
from .experiments.motor_experiment import (
    FaultClass,
    MotorDatasetOptions,
    MotorExperimentOptions,
    load_motor_experiment,
)

__all__ = [
    "ExperimentOptions",
    "load_experiment",
    "FaultClass",
    "MotorDatasetOptions",
    "MotorExperimentOptions",
    "load_motor_experiment",
]
