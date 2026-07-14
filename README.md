# Motor dataset experiments

This repository contains the motor-dataset adaptation of the tokenization and anomaly-detection workflow used in the paper. The main goal is to evaluate the same method on motor signals extracted from the MATLAB-based motor dataset, rather than on the earlier UCR benchmark experiments.

## Dataset
The dataset can be downloaded via [IEE dataport](https://ieee-dataport.org/open-access/experimental-database-detecting-and-diagnosing-rotor-broken-bar-three-phase-induction). The .mat files should be downloaded to [motor_data/struct_r1b_R1.mat](motor_data/struct_r1b_R1.mat), [motor_data/struct_r2b_R1.mat](motor_data/struct_r2b_R1.mat)... and finally [motor_data/struct_rs_R1.mat](motor_data/struct_rs_R1.mat)


## Scope

The supported workflow in this repository is the motor pipeline:

- load a motor experiment configuration from the JSON files in [experiments/motor_experiments](experiments/motor_experiments)
- read the MATLAB motor data via [src/vicky/matlab_motor.py](src/vicky/matlab_motor.py)
- train the tokenizer and run the downstream anomaly analysis with [src/vicky/run_motor_experiment.py](src/vicky/run_motor_experiment.py)

The UCR-specific modules are kept only as legacy compatibility material and are not part of the primary paper workflow.

## Quick start

1. Create and activate the project environment. I recommend using uv.
2. Run a motor experiment configuration:

```bash
python -m vicky.run_motor_experiment experiments/motor_experiments/motor_baseline_bucket.json
```


## Repository layout

- [src/vicky/run_motor_experiment.py](src/vicky/run_motor_experiment.py): main motor experiment entry point
- [src/vicky/experiments/motor_experiment.py](src/vicky/experiments/motor_experiment.py): motor experiment config schema and loader
- [src/vicky/matlab_motor.py](src/vicky/matlab_motor.py): adapter for the MATLAB motor dataset
- [experiments/motor_experiments](experiments/motor_experiments): example motor experiment configurations

