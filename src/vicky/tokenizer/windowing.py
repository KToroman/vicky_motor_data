from typing import Any, Iterator, List

import numpy as np
import numpy.typing as npt
from scipy.signal import ShortTimeFFT

from ..config import MapperFunctionName


def _as_int_param(value: Any, name: str) -> int:
    if isinstance(value, list):
        raise ValueError(f"{name} must be a scalar numeric value, got list")
    return int(value)


def _as_float_param(value: Any, name: str) -> float:
    if isinstance(value, list):
        raise ValueError(f"{name} must be a scalar numeric value, got list")
    return float(value)


def _resolve_mapper_params(
    ds: npt.NDArray[np.float32],
    mapper: MapperFunctionName,
    mapper_params: dict,
) -> dict:
    if mapper != "cdf_image":
        return mapper_params

    resolved = dict(mapper_params)
    if "bin_edges" in resolved:
        return resolved

    num_bins = resolved.get("num_bins", None)
    if num_bins is None:
        raise ValueError(
            "cdf_image mapper requires either 'bin_edges' or 'num_bins' in mapper_params"
        )
    resolved["bin_edges"] = list(get_bin_edges(ds, int(num_bins)))
    return resolved


def win_mean_std(window: npt.NDArray[np.float32], **args):
    points_per_cell: int = int(args.get("points_per_cell", 5))
    if points_per_cell <= 0:
        raise ValueError("points_per_cell must be > 0")
    if window.size % points_per_cell != 0:
        raise ValueError(
            "Window size "
            f"{window.size} must be divisible by points_per_cell "
            f"{points_per_cell} for mean_std mapping"
        )
    w = np.reshape(window, (-1, points_per_cell))
    mean = np.nanmean(w, axis=-1, keepdims=False, dtype="float32")
    std = np.nanstd(w, axis=-1, keepdims=False, dtype="float32")
    min = np.nanmin(w, axis=-1, keepdims=False)
    max = np.nanmax(w, axis=-1, keepdims=False)
    return np.concatenate([mean, std, min, max])


def timeslices(window: np.ndarray, timeslice_size: int) -> np.ndarray:
    """Split a window into non-overlapping timeslices."""
    return window.reshape(-1, timeslice_size)


def get_bin_edges(data: np.ndarray, num_bins: int) -> np.ndarray:
    """Get bin edges for the given data and number of bins.
    Each bin edge will be moved + epsilon to ensure that the max value
    falls into the last bin."""
    min_val, max_val = data.min(), data.max()
    edges = np.linspace(min_val, max_val, num_bins + 1)
    edges[-1] += 1e-6
    return edges


def _piecewise_remap_frequency_axis(
    img: np.ndarray,
    sample_rate_hz: float,
    nfft: int,
    num_bins: int,
    low_hz: float,
    split_hz: float,
    high_bins: int,
    pooling: str,
) -> np.ndarray:
    if sample_rate_hz <= 0.0:
        raise ValueError("sample_rate_hz must be > 0")
    if nfft <= 0:
        raise ValueError("nfft must be > 0")
    if num_bins < 2:
        raise ValueError("num_bins must be >= 2")

    nyquist = 0.5 * float(sample_rate_hz)
    low_start = float(np.clip(low_hz, 0.0, nyquist))
    split = float(np.clip(split_hz, 0.0, nyquist))
    if low_start >= split:
        raise ValueError(
            "piecewise_low_hz must be < piecewise_split_hz "
            f"(got {low_start} vs {split})"
        )
    high = int(np.clip(high_bins, 0, num_bins - 1))
    if split >= nyquist:
        high = 0
    low = int(num_bins - high)

    freqs = np.fft.rfftfreq(int(nfft), d=1.0 / float(sample_rate_hz))
    out = np.zeros((num_bins, img.shape[1]), dtype=np.float32)
    pooling_mode = str(pooling).strip().lower()

    def _fill_region(
        start_hz: float, end_hz: float, count: int, out_offset: int
    ) -> None:
        if count <= 0:
            return
        edges = np.linspace(start_hz, end_hz, count + 1, dtype=np.float64)
        for i in range(count):
            lo = float(edges[i])
            hi = float(edges[i + 1])
            is_last_global = (out_offset + i) == (num_bins - 1)
            if is_last_global:
                mask = (freqs >= lo) & (freqs <= hi)
            else:
                mask = (freqs >= lo) & (freqs < hi)

            if np.any(mask):
                band = img[mask, :]
            else:
                mid = 0.5 * (lo + hi)
                nearest_idx = int(
                    np.clip(np.searchsorted(freqs, mid), 0, len(freqs) - 1)
                )
                band = img[nearest_idx : nearest_idx + 1, :]

            if pooling_mode == "max":
                out[out_offset + i, :] = np.max(band, axis=0)
            else:
                out[out_offset + i, :] = np.mean(band, axis=0, dtype=np.float32)

    _fill_region(low_start, split, low, 0)
    if high > 0:
        _fill_region(split, nyquist, high, low)
    return out


def get_cdf_image(
    window: np.ndarray,
    timeslice_size: int,
    bin_edges: np.ndarray,
) -> np.ndarray:
    """Convert a window of data into a CDF image.
    The window is first split into non-overlapping timeslices of size
    *timeslice_size*. Each timeslice is binned into *num_bins* bins, and
    the resulting histogram is normalized to a PDF. The CDF is then computed
    from the PDF, yielding a 2D array of shape
    (window_size // timeslice_size, num_bins).
    """
    if len(window) % timeslice_size != 0:
        raise ValueError(
            f"Window size ({len(window)}) must be divisible by timeslice_size ({timeslice_size})"
        )
    num_bins = len(bin_edges) - 1
    if num_bins < 2:
        raise ValueError(f"num_bins must be > 1, got edges: {bin_edges}")
    cdf_image = timeslices(window, timeslice_size)

    bin_indices = np.clip(np.digitize(cdf_image, bin_edges) - 1, 0, num_bins - 1)
    num_timeslices = int(bin_indices.shape[0])
    offsets = (np.arange(num_timeslices, dtype=np.int64) * num_bins)[:, None]
    flat_indices = (bin_indices.astype(np.int64, copy=False) + offsets).ravel()
    counts = np.bincount(flat_indices, minlength=num_timeslices * num_bins).reshape(
        num_timeslices, num_bins
    )
    pdf = counts.astype(np.float32, copy=False) / float(timeslice_size)
    cdf_image = np.cumsum(pdf, axis=-1)
    return cdf_image


def get_spectrogram_image(
    window: np.ndarray,
    timeslice_size: int,
    num_bins: int,
    noverlap: int = 0,
    nfft: int | None = None,
    sample_rate_hz: float = 1.0,
    log_scale: bool = True,
    db_scale: bool = False,
    db_floor_db: float = -80.0,
    freq_scale: str = "linear",
    piecewise_low_hz: float = 0.0,
    piecewise_split_hz: float = 400.0,
    piecewise_high_bins: int = 0,
    freq_pooling: str = "mean",
    normalize: bool = False,
) -> np.ndarray:
    if timeslice_size <= 0:
        raise ValueError("timeslice_size must be > 0")
    if num_bins < 2:
        raise ValueError("num_bins must be >= 2")
    if len(window) % timeslice_size != 0:
        raise ValueError(
            f"Window size ({len(window)}) must be divisible by timeslice_size ({timeslice_size})"
        )
    if noverlap < 0 or noverlap >= timeslice_size:
        raise ValueError("noverlap must satisfy 0 <= noverlap < timeslice_size")

    target_time_bins = int(len(window) // timeslice_size)
    effective_nfft = (
        max(int(timeslice_size), int(2 * (num_bins - 1))) if nfft is None else int(nfft)
    )
    if effective_nfft < int(timeslice_size):
        raise ValueError("nfft must be >= timeslice_size")
    stft = ShortTimeFFT.from_window(
        ("tukey", 0.25),
        fs=1.0,
        nperseg=int(timeslice_size),
        noverlap=int(noverlap),
        fft_mode="onesided",
        mfft=int(effective_nfft),
        scale_to="magnitude",
    )
    # Avoid zero-padding edge artifacts at the first/last time bins.
    spec = stft.stft(np.asarray(window, dtype=np.float32), padding="edge")

    img = np.asarray(np.abs(spec), dtype=np.float32)

    freq_scale_mode = str(freq_scale).strip().lower()
    if freq_scale_mode == "piecewise":
        img = _piecewise_remap_frequency_axis(
            img=img,
            sample_rate_hz=float(sample_rate_hz),
            nfft=int(effective_nfft),
            num_bins=int(num_bins),
            low_hz=float(piecewise_low_hz),
            split_hz=float(piecewise_split_hz),
            high_bins=int(piecewise_high_bins),
            pooling=str(freq_pooling),
        )
    else:
        if img.shape[0] > num_bins:
            img = img[:num_bins, :]
        elif img.shape[0] < num_bins:
            pad = np.zeros((num_bins - img.shape[0], img.shape[1]), dtype=np.float32)
            img = np.concatenate([img, pad], axis=0)

    if img.shape[1] > target_time_bins:
        # ShortTimeFFT can yield one extra border-affected frame for centered windows.
        # Keep the latest frames to avoid a systematically odd first timeslice.
        start = int(img.shape[1] - target_time_bins)
        img = img[:, start : start + target_time_bins]
    elif img.shape[1] < target_time_bins:
        pad = np.zeros(
            (img.shape[0], target_time_bins - img.shape[1]), dtype=np.float32
        )
        img = np.concatenate([img, pad], axis=1)

    if db_scale:
        # Magnitude spectrogram to relative dB scale.
        # Keep a finite floor to avoid -inf and extreme ranges.
        eps = np.finfo(np.float32).tiny
        ref = float(np.max(img, initial=0.0))
        if ref > eps:
            img = 20.0 * np.log10(np.maximum(img, eps) / ref)
        else:
            img = np.full_like(img, float(db_floor_db), dtype=np.float32)
        img = np.maximum(img, float(db_floor_db)).astype(np.float32, copy=False)
    elif log_scale:
        img = np.log1p(img)
    if normalize:
        mn = float(np.min(img, initial=0.0))
        mx = float(np.max(img, initial=0.0))
        if mx > mn:
            img = (img - mn) / (mx - mn)
        else:
            img = np.zeros_like(img, dtype=np.float32)

    # Match image orientation used by cdf_image mapper: (time, freq)
    return np.asarray(img.T, dtype=np.float32)


def get_windows(
    ds: npt.NDArray[np.float32],
    stride: int,
    mapper: MapperFunctionName = "raw",
    window_size: int = 10,
    **mapper_params: int | float | List,
):
    if ds.ndim != 1:
        raise ValueError("ds must be a one-dimensional vector")
    if window_size <= 0:
        raise ValueError("window_size must be > 0")
    if stride <= 0:
        raise ValueError("stride must be > 0")
    if ds.shape[0] < window_size:
        raise ValueError("ds length must be >= window_size")

    resolved_mapper_params = _resolve_mapper_params(
        ds=np.asarray(ds, dtype=np.float32),
        mapper=mapper,
        mapper_params=mapper_params,
    )

    windows = np.lib.stride_tricks.sliding_window_view(ds, window_shape=window_size)[
        ::stride
    ]

    if mapper == "raw":
        windows = windows
    elif mapper == "mean_std":

        def _win_mean_std(a):
            return win_mean_std(a, **resolved_mapper_params)

        windows = np.apply_along_axis(_win_mean_std, 1, windows)
    elif mapper == "cdf_image":
        bin_edges = np.asarray(resolved_mapper_params["bin_edges"], dtype=np.float32)
        timeslice_size = int(resolved_mapper_params["points_per_cell"])  # type: ignore

        def _cdf_image(a):
            return get_cdf_image(a, timeslice_size, bin_edges)

        windows = np.apply_along_axis(_cdf_image, 1, windows)
    elif mapper in {"spectrogram"}:
        timeslice_size = int(resolved_mapper_params["points_per_cell"])  # type: ignore
        num_bins = int(resolved_mapper_params["num_bins"])
        noverlap = int(resolved_mapper_params.get("noverlap", 0))
        nfft = int(resolved_mapper_params.get("nfft", 0)) or None
        sample_rate_hz = float(resolved_mapper_params.get("sample_rate_hz", 1.0))
        log_scale = bool(resolved_mapper_params.get("log_scale", True))
        db_scale = bool(resolved_mapper_params.get("db_scale", False))
        db_floor_db = float(resolved_mapper_params.get("db_floor_db", -80.0))
        freq_scale = str(resolved_mapper_params.get("freq_scale", "linear"))
        piecewise_low_hz = float(resolved_mapper_params.get("piecewise_low_hz", 0.0))
        piecewise_split_hz = float(
            resolved_mapper_params.get("piecewise_split_hz", 400.0)
        )
        piecewise_high_bins = int(resolved_mapper_params.get("piecewise_high_bins", 0))
        freq_pooling = str(resolved_mapper_params.get("freq_pooling", "mean"))
        normalize = bool(resolved_mapper_params.get("normalize", False))

        def _spectrogram(a):
            return get_spectrogram_image(
                a,
                timeslice_size=timeslice_size,
                num_bins=num_bins,
                noverlap=noverlap,
                nfft=nfft,
                sample_rate_hz=sample_rate_hz,
                log_scale=log_scale,
                db_scale=db_scale,
                db_floor_db=db_floor_db,
                freq_scale=freq_scale,
                piecewise_low_hz=piecewise_low_hz,
                piecewise_split_hz=piecewise_split_hz,
                piecewise_high_bins=piecewise_high_bins,
                freq_pooling=freq_pooling,
                normalize=normalize,
            )

        windows = np.apply_along_axis(_spectrogram, 1, windows)
    elif mapper == "cdf":
        raise NotImplementedError("CDF")
    elif mapper == "pdf":
        raise NotImplementedError("PDF")
    else:
        raise ValueError("unknown map function")
    return np.asarray(windows, dtype=np.float32)


def map_window(
    window: npt.NDArray[np.float32],
    mapper: MapperFunctionName = "raw",
    **mapper_params: int | float | List,
) -> npt.NDArray[np.float32]:
    if mapper == "raw":
        mapped = window
    elif mapper == "mean_std":
        mapped = win_mean_std(window, **mapper_params)
    elif mapper == "cdf_image":
        bin_edges = np.asarray(mapper_params["bin_edges"], dtype=np.float32)
        timeslice_size = int(mapper_params["points_per_cell"])  # type: ignore
        mapped = get_cdf_image(window, timeslice_size, bin_edges)
    elif mapper in {"spectrogram"}:
        timeslice_size = int(mapper_params["points_per_cell"])  # type: ignore
        num_bins = _as_int_param(mapper_params["num_bins"], "num_bins")
        noverlap = _as_int_param(mapper_params.get("noverlap", 0), "noverlap")
        nfft_raw = _as_int_param(mapper_params.get("nfft", 0), "nfft")
        nfft = nfft_raw or None
        sample_rate_hz = _as_float_param(
            mapper_params.get("sample_rate_hz", 1.0), "sample_rate_hz"
        )
        log_scale = bool(mapper_params.get("log_scale", True))
        db_scale = bool(mapper_params.get("db_scale", False))
        db_floor_db = _as_float_param(
            mapper_params.get("db_floor_db", -80.0), "db_floor_db"
        )
        freq_scale = str(mapper_params.get("freq_scale", "linear"))
        piecewise_low_hz = _as_float_param(
            mapper_params.get("piecewise_low_hz", 0.0), "piecewise_low_hz"
        )
        piecewise_split_hz = _as_float_param(
            mapper_params.get("piecewise_split_hz", 400.0), "piecewise_split_hz"
        )
        piecewise_high_bins = _as_int_param(
            mapper_params.get("piecewise_high_bins", 0), "piecewise_high_bins"
        )
        freq_pooling = str(mapper_params.get("freq_pooling", "mean"))
        normalize = bool(mapper_params.get("normalize", False))
        mapped = get_spectrogram_image(
            window,
            timeslice_size=timeslice_size,
            num_bins=num_bins,
            noverlap=noverlap,
            nfft=nfft,
            sample_rate_hz=sample_rate_hz,
            log_scale=log_scale,
            db_scale=db_scale,
            db_floor_db=db_floor_db,
            freq_scale=freq_scale,
            piecewise_low_hz=piecewise_low_hz,
            piecewise_split_hz=piecewise_split_hz,
            piecewise_high_bins=piecewise_high_bins,
            freq_pooling=freq_pooling,
            normalize=normalize,
        )
    elif mapper == "cdf":
        raise NotImplementedError("CDF")
    elif mapper == "pdf":
        raise NotImplementedError("PDF")
    else:
        raise ValueError("unknown map function")
    return np.asarray(mapped, dtype=np.float32)


def count_windows_for_segments(
    ds_length: int,
    segment_lengths: list[int] | None,
    stride: int,
    window_size: int,
) -> int:
    if window_size <= 0:
        raise ValueError("window_size must be > 0")
    if stride <= 0:
        raise ValueError("stride must be > 0")

    if not segment_lengths:
        if ds_length < window_size:
            return 0
        return ((ds_length - window_size) // stride) + 1

    if any(length <= 0 for length in segment_lengths):
        raise ValueError("segment_lengths must contain only positive values")
    if sum(segment_lengths) != ds_length:
        raise ValueError(
            "sum(segment_lengths) must match ds length when provided "
            f"(got {sum(segment_lengths)} vs {ds_length})"
        )

    total = 0
    for segment_length in segment_lengths:
        if segment_length >= window_size:
            total += ((segment_length - window_size) // stride) + 1
    print(f"Total windows that will be generated: {total}")
    return total


def iter_windows_for_segments(
    ds: npt.NDArray[np.float32],
    segment_lengths: list[int] | None,
    stride: int,
    mapper: MapperFunctionName = "raw",
    window_size: int = 10,
    **mapper_params: int | float | List,
) -> Iterator[npt.NDArray[np.float32]]:
    if ds.ndim != 1:
        raise ValueError("ds must be a one-dimensional vector")
    if window_size <= 0:
        raise ValueError("window_size must be > 0")
    if stride <= 0:
        raise ValueError("stride must be > 0")

    resolved_mapper_params = _resolve_mapper_params(
        ds=np.asarray(ds, dtype=np.float32),
        mapper=mapper,
        mapper_params=mapper_params,
    )

    segments = segment_lengths if segment_lengths else [int(ds.shape[0])]
    if segment_lengths:
        if any(length <= 0 for length in segment_lengths):
            raise ValueError("segment_lengths must contain only positive values")
        if sum(segment_lengths) != int(ds.shape[0]):
            raise ValueError(
                "sum(segment_lengths) must match ds length when provided "
                f"(got {sum(segment_lengths)} vs {int(ds.shape[0])})"
            )

    cursor = 0
    for segment_length in segments:
        segment = np.asarray(ds[cursor : cursor + segment_length], dtype=np.float32)
        cursor += segment_length
        if segment.shape[0] < window_size:
            continue
        last_start = segment.shape[0] - window_size
        for start in range(0, last_start + 1, stride):
            window = segment[start : start + window_size]
            yield map_window(window, mapper=mapper, **resolved_mapper_params)


def get_windows_for_segments(
    ds: npt.NDArray[np.float32],
    segment_lengths: list[int] | None,
    stride: int,
    mapper: MapperFunctionName = "raw",
    window_size: int = 10,
    **mapper_params: int | float | List,
) -> npt.NDArray[np.float32]:
    windows = list(
        iter_windows_for_segments(
            ds=ds,
            segment_lengths=segment_lengths,
            stride=stride,
            mapper=mapper,
            window_size=window_size,
            **mapper_params,
        )
    )
    if not windows:
        raise ValueError(
            "No windows were created from provided segments. "
            "Ensure at least one segment has length >= window_size."
        )
    return np.stack(windows, axis=0)
