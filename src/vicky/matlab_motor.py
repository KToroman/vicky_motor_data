import json
from pathlib import Path
from typing import cast

import attrs
import h5py
import numpy as np
import numpy.typing as npt
from scipy.signal import butter, sosfilt, sosfiltfilt

from .dataset import SampleMeta


@attrs.define(frozen=True)
class MatlabMotorSampleRef:
    sample_id: str
    fault_class: str
    load_key: str
    run_id: int
    channel: str


def _normalize_minmax(series: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    arr = np.asarray(series, dtype=np.float32)
    data_min = float(np.min(arr, initial=0.0))
    data_max = float(np.max(arr, initial=0.0))
    data_range = data_max - data_min
    if data_range <= 0.0:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - data_min) / data_range


def _normalize_minmax_with_bounds(
    series: npt.NDArray[np.float32],
    data_min: float,
    data_max: float,
) -> npt.NDArray[np.float32]:
    arr = np.asarray(series, dtype=np.float32)
    lo = float(data_min)
    hi = float(data_max)
    span = hi - lo
    if span <= 0.0:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - lo) / span


def _anti_aliased_decimate(
    series: npt.NDArray[np.float32], factor: int
) -> npt.NDArray[np.float32]:
    """Low-pass then decimate using a boxcar FIR.

    This is a lightweight anti-aliasing stage that works without external
    dependencies. For factor <= 1, the input is returned unchanged.
    """
    if factor <= 1:
        return np.asarray(series, dtype=np.float32)
    if factor < 1:
        raise ValueError("decimation factor must be >= 1")

    arr = np.asarray(series, dtype=np.float32).reshape(-1)
    if arr.shape[0] == 0:
        return arr

    # Boxcar FIR with length = factor provides a simple anti-alias low-pass
    # before downsampling.
    kernel = np.ones(int(factor), dtype=np.float32) / float(factor)
    filtered = np.convolve(arr, kernel, mode="same")
    return np.asarray(filtered[::factor], dtype=np.float32)


def _lowpass_filter(
    series: npt.NDArray[np.float32],
    cutoff_hz: float,
    sample_rate_hz: float,
    order: int = 4,
) -> npt.NDArray[np.float32]:
    arr = np.asarray(series, dtype=np.float32).reshape(-1)
    if arr.shape[0] == 0:
        return arr

    fs = float(sample_rate_hz)
    cutoff = float(cutoff_hz)
    if fs <= 0.0:
        raise ValueError("sample_rate_hz must be > 0 when lowpass_cutoff_hz is set")
    if cutoff <= 0.0:
        raise ValueError("lowpass_cutoff_hz must be > 0 when provided")

    nyquist = 0.5 * fs
    if cutoff >= nyquist:
        return arr

    wn = cutoff / nyquist
    sos = butter(int(order), float(wn), btype="lowpass", output="sos", fs=fs)
    if arr.shape[0] > 3 * (2 * int(order) + 1):
        try:
            return np.asarray(sosfiltfilt(sos, arr), dtype=np.float32)
        except ValueError:
            pass
    return np.asarray(sosfilt(sos, arr), dtype=np.float32)


@attrs.define
class MatlabMotorDatasetAdapter:
    spec_path: Path
    selected_channels: list[str] = attrs.field(factory=list)

    _spec: dict = attrs.field(init=False)

    def __attrs_post_init__(self) -> None:
        object.__setattr__(self, "spec_path", self.spec_path.resolve())
        spec = json.loads(self.spec_path.read_text(encoding="utf-8"))
        object.__setattr__(self, "_spec", spec)

    @property
    def dataset_name(self) -> str:
        return str(self._spec.get("dataset", "matlab_motor"))

    @property
    def monitored_channels(self) -> list[str]:
        channels = self._spec.get("monitored_channel_keys", [])
        if not channels:
            channels = self._spec.get("channel_keys", [])
        if self.selected_channels:
            selected = set(self.selected_channels)
            channels = [c for c in channels if c in selected]
        return list(channels)

    @property
    def load_keys(self) -> list[str]:
        return list(self._spec.get("load_keys", []))

    @property
    def fault_classes(self) -> list[str]:
        return sorted(self._spec.get("class_struct_name", {}).keys())

    @property
    def run_count(self) -> int:
        return int(self._spec.get("run_count_expected", 10))

    def _parse_sample_id(self, sample_id: str) -> MatlabMotorSampleRef:
        try:
            fault_class, load_key, run_part, channel = sample_id.split("|")
            run_id = int(run_part.replace("run", ""))
        except Exception as exc:
            raise ValueError(
                "sample_id format must be '<fault>|<load>|runNN|<channel>'"
            ) from exc

        return MatlabMotorSampleRef(
            sample_id=sample_id,
            fault_class=fault_class,
            load_key=load_key,
            run_id=run_id,
            channel=channel,
        )

    def make_sample_id(
        self, fault_class: str, load_key: str, run_id: int, channel: str
    ) -> str:
        return f"{fault_class}|{load_key}|run{run_id:02d}|{channel}"

    def list_samples(self) -> list[SampleMeta]:
        out: list[SampleMeta] = []
        for fault_class in self.fault_classes:
            for load_key in self.load_keys:
                for run_id in range(self.run_count):
                    for channel in self.monitored_channels:
                        sid = self.make_sample_id(
                            fault_class, load_key, run_id, channel
                        )
                        out.append(
                            SampleMeta(
                                sample_id=sid,
                                dataset_name=self.dataset_name,
                                split="full",
                                channel=channel,
                                load_condition=load_key,
                                run_id=run_id,
                                label=fault_class,
                            )
                        )
        return out

    def _mat_file_for_fault_class(self, fault_class: str) -> Path:
        mat_files = self._spec["source"]["mat_files"]
        path = Path(str(mat_files[fault_class]))
        if not path.is_absolute():
            path = (self.spec_path.parent.parent / path).resolve()
        return path

    def _root_group_for_fault_class(self, fault_class: str) -> str:
        return str(self._spec["class_struct_name"][fault_class])

    def load_signal(
        self,
        sample_id: str,
        channel: str | None = None,
        normalize: bool = True,
        decimation_factor: int = 1,
        trim_start_samples: int = 0,
        normalization_min: float | None = None,
        normalization_max: float | None = None,
        lowpass_cutoff_hz: float | None = None,
        sample_rate_hz: float | None = None,
    ) -> npt.NDArray[np.float32]:
        ref = self._parse_sample_id(sample_id)
        effective_channel = channel or ref.channel
        mat_path = self._mat_file_for_fault_class(ref.fault_class)
        root_group = self._root_group_for_fault_class(ref.fault_class)

        with h5py.File(mat_path, "r") as h5f:
            root = cast(h5py.Group, h5f[root_group])
            group = cast(h5py.Group, root[ref.load_key])
            chan_ds = cast(h5py.Dataset, group[effective_channel])

            signal_ref = chan_ds[ref.run_id, 0]
            signal_ds = cast(h5py.Dataset, h5f[signal_ref])

            signal = np.asarray(signal_ds, dtype=np.float32).reshape(-1)

        trim_n = int(trim_start_samples)
        if trim_n < 0:
            raise ValueError("trim_start_samples must be >= 0")
        if trim_n > 0:
            signal = np.asarray(signal[trim_n:], dtype=np.float32)

        if lowpass_cutoff_hz is not None:
            signal = _lowpass_filter(
                signal,
                cutoff_hz=float(lowpass_cutoff_hz),
                sample_rate_hz=(
                    float(sample_rate_hz)
                    if sample_rate_hz is not None
                    else float("nan")
                ),
            )

        signal = _anti_aliased_decimate(signal, int(decimation_factor))
        if normalize:
            if normalization_min is not None and normalization_max is not None:
                signal = _normalize_minmax_with_bounds(
                    signal,
                    data_min=float(normalization_min),
                    data_max=float(normalization_max),
                )
            else:
                signal = _normalize_minmax(signal)
        return signal

    def load_runs_for_load(
        self,
        fault_class: str,
        load_key: str,
        channel: str,
        normalize: bool = True,
        decimation_factor: int = 1,
        trim_start_samples: int = 0,
        normalization_min: float | None = None,
        normalization_max: float | None = None,
        lowpass_cutoff_hz: float | None = None,
        sample_rate_hz: float | None = None,
    ) -> list[npt.NDArray[np.float32]]:
        runs: list[npt.NDArray[np.float32]] = []
        for run_id in range(self.run_count):
            sid = self.make_sample_id(fault_class, load_key, run_id, channel)
            runs.append(
                self.load_signal(
                    sid,
                    normalize=normalize,
                    decimation_factor=decimation_factor,
                    trim_start_samples=trim_start_samples,
                    normalization_min=normalization_min,
                    normalization_max=normalization_max,
                    lowpass_cutoff_hz=lowpass_cutoff_hz,
                    sample_rate_hz=sample_rate_hz,
                )
            )
        return runs

    def load_file_runs_grouped_by_load(
        self,
        fault_class: str,
        channel: str,
        normalize: bool = True,
        decimation_factor: int = 1,
        trim_start_samples: int = 0,
        normalization_min: float | None = None,
        normalization_max: float | None = None,
        lowpass_cutoff_hz: float | None = None,
        sample_rate_hz: float | None = None,
    ) -> dict[str, list[npt.NDArray[np.float32]]]:
        return {
            load_key: self.load_runs_for_load(
                fault_class=fault_class,
                load_key=load_key,
                channel=channel,
                normalize=normalize,
                decimation_factor=decimation_factor,
                trim_start_samples=trim_start_samples,
                normalization_min=normalization_min,
                normalization_max=normalization_max,
                lowpass_cutoff_hz=lowpass_cutoff_hz,
                sample_rate_hz=sample_rate_hz,
            )
            for load_key in self.load_keys
        }

    def build_split(self) -> dict[str, list[str]]:
        # Kept for adapter compatibility. Split strategy is intentionally not
        # encoded here; downstream pipeline can decide grouping later.
        all_ids = [m.sample_id for m in self.list_samples()]
        return {"full": all_ids}

    def get_labels(self) -> dict[str, object]:
        return {
            "task": "broken_bar_detection",
            "normal_label": "healthy",
            "anomaly_labels": ["1b", "2b", "3b", "4b"],
            "load_keys": list(self._spec.get("load_keys", [])),
            "channels": self.monitored_channels,
        }
