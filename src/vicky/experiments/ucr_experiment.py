import json
import os
import pathlib

import attrs
import cattrs
import numpy as np
import numpy.typing as npt

from ..tokenizer.options import VQVAEParams
from ..ucr import Dataset, find_dataset, list_datasets
from .common import TransformerOptions


DS_FILTER = {
    14,
    15,
    16,
    17,
    18,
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


@attrs.define
class UCRExperimentOptions:
    experiment_dir: str
    name: str
    transformer_options: TransformerOptions
    vqvae_options: VQVAEParams
    dataset_id: int = -1

    def load_data(self, rel_path: pathlib.Path | str, dtype: npt.DTypeLike = "float32"):
        p = self.data_dir / rel_path
        assert p.exists()
        if p.suffix in {".np", ".npy"}:
            return np.load(p)
        elif p.suffix == ".csv":
            return np.loadtxt(p, dtype=dtype)
        else:
            raise KeyError(rel_path)

    def get_dataset(self) -> Dataset:
        return find_dataset(self.dataset_id)

    @property
    def data_dir(self) -> pathlib.Path:
        dd = pathlib.Path(self.experiment_dir) / self.name / self.get_dataset().name
        dd_old = pathlib.Path(self.experiment_dir) / self.name / f"ds_{self.dataset_id}"
        if not dd.exists():
            if dd_old.exists():
                dd_old.rename(dd)
            else:
                os.makedirs(dd, exist_ok=True)
        return dd

    @property
    def custom_state(self) -> pathlib.Path:
        sd = self.data_dir / "state"
        os.makedirs(sd, exist_ok=True)
        return sd

    @property
    def tokenizer_weights_path(self) -> pathlib.Path:
        return self.custom_state / "tokenizer.weights.h5"

    @property
    def anomaly_weights_path(self) -> pathlib.Path:
        return self.custom_state / "anomaly.weights.h5"

    @property
    def train_tokens_path(self) -> pathlib.Path:
        return self.data_dir / "train_tokens.csv"

    def has_tokens(self):
        return self.test_tokens_path.exists() and self.train_tokens_path.exists()

    def has_scores(self):
        return self.report_path.exists()

    @property
    def test_tokens_path(self) -> pathlib.Path:
        return self.data_dir / "all_tokens.csv"

    @property
    def report_path(self) -> pathlib.Path:
        return self.data_dir / "eval.csv"


def load_ucr_experiment(path: pathlib.Path, dataset_id: int = -1):
    res = cattrs.structure(json.loads(path.read_text()), UCRExperimentOptions)
    if dataset_id > 0:
        res.dataset_id = dataset_id
    assert res.dataset_id > 0
    return res


def get_used_datasets() -> list[Dataset]:
    res = []
    for dataset in sorted(list_datasets(), key=lambda ds: ds.ds_id):
        for prefix in DS_FILTER:
            if isinstance(prefix, str):
                if dataset.name.startswith(prefix):
                    res.append(dataset)
            elif dataset.ds_id == prefix:
                res.append(dataset)
    return res


def get_unfiltered_datasets() -> list[Dataset]:
    res = []
    for dataset in sorted(list_datasets(), key=lambda ds: ds.ds_id):
        excluded = any(
            (isinstance(f, str) and dataset.name.startswith(f))
            or (isinstance(f, int) and dataset.ds_id == f)
            for f in DS_FILTER
        )
        if not excluded:
            res.append(dataset)
    return res


__all__ = [
    "DS_FILTER",
    "UCRExperimentOptions",
    "load_ucr_experiment",
    "get_used_datasets",
    "get_unfiltered_datasets",
]
