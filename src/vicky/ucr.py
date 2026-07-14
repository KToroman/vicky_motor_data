import os
import tempfile
import zipfile

import attrs
import numpy as np
import numpy.typing as npt
import requests


@attrs.define(frozen=True)
class Dataset:
    ds_id: int
    path: str
    name: str
    anomaly_start: int
    anomaly_end: int
    training_end: int
    training_start: int = 0

    @property
    def title(self) -> str:
        name = os.path.basename(self.path).split("_")[3]
        return f"{name} ({self.ds_id})"


DOWNLOAD_LINK = "https://www.cs.ucr.edu/~eamonn/time_series_data_2018/UCR_TimeSeriesAnomalyDatasets2021.zip"
ARCHIVE_NAME = "UCR_TimeSeriesAnomalyDatasets2021.zip"


def get_dataset_path() -> str:
    base = os.getenv("UCR_DATASET_ROOT", "~/.local/share/ucr_dataset")
    p = os.path.expanduser(base)
    if not os.path.exists(p):
        os.makedirs(p, exist_ok=True)
    return p


# 012_UCR_Anomaly_tiltAPB1_100000_114283_114350.txt


def initialize() -> str:
    base_dir = get_dataset_path()
    archive_path = os.path.join(base_dir, ARCHIVE_NAME)
    if not os.path.exists(archive_path):
        with requests.get(DOWNLOAD_LINK, stream=True) as r:
            r.raise_for_status()
            with tempfile.TemporaryDirectory(dir=base_dir) as td:
                download_path = os.path.join(td, ARCHIVE_NAME)
                with open(download_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)
                os.rename(download_path, archive_path)
    return archive_path


def list_datasets() -> list[Dataset]:
    archive_path = initialize()
    res: list[Dataset] = []

    with zipfile.ZipFile(archive_path, "r") as zf:
        for f in zf.filelist:
            try:
                if f.filename.endswith(".txt"):
                    fn = os.path.basename(f.filename[:-4])
                    ds_id, fn = fn.split("_", 1)
                    _, ds_testlen, ds_anom_start, ds_anom_end = fn.rsplit(
                        "_", 3
                    )
                    ds = Dataset(
                        ds_id=int(ds_id),
                        name=fn,
                        path=f.filename,
                        training_start=0,
                        training_end=int(ds_testlen),
                        anomaly_start=int(ds_anom_start),
                        anomaly_end=int(ds_anom_end),
                    )
                    res.append(ds)
            except:
                pass
    return res


def find_dataset(dataset_id: int) -> Dataset:
    for d in list_datasets():
        if d.ds_id == dataset_id:
            return d
    raise KeyError(dataset_id)


def read_dataset(dataset: Dataset, normalize: bool) -> npt.NDArray[np.float32]:
    archive_path = initialize()

    with zipfile.ZipFile(archive_path, "r") as zf:
        fdata = zf.read(name=dataset.path).decode("utf-8")

        data = np.array([float(f) for f in fdata.split()], dtype="float32")
        if normalize:
            t_data = data[dataset.training_start : dataset.training_end]
            data_min = float(np.min(t_data))
            data_range = float(np.max(t_data)) - data_min
            if data_range > 0.0:
                data -= data_min
                data /= data_range
            else:
                data.fill(0.0)
        return data


def read_train_dataset(
    dataset: Dataset, normalize: bool
) -> npt.NDArray[np.float32]:
    data = read_dataset(dataset, normalize)
    return data[dataset.training_start : dataset.training_end]


def read_test_dataset(
    dataset: Dataset, normalize: bool
) -> npt.NDArray[np.float32]:
    return read_dataset(dataset, normalize)
