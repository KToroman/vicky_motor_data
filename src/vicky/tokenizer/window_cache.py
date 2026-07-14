from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import attrs
import numpy as np
import numpy.typing as npt
import tensorflow as tf

from .options import MapperFunctionName
from ..diagnostics import append_jsonl, bytes_to_mib
from .windowing import map_window


@attrs.define(frozen=True)
class WindowCacheInfo:
    train_path: Path
    val_path: Path | None
    sample_shape: tuple[int, ...]
    train_count: int
    val_count: int


def _to_jsonable(value):
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _to_jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def _count_windows(length: int, stride: int, window_size: int) -> int:
    if length < window_size:
        return 0
    return ((length - window_size) // stride) + 1


def _cache_key(
    ds_length: int,
    segment_lengths: list[int],
    stride: int,
    mapper: MapperFunctionName,
    window_size: int,
    mapper_params: dict,
    validation_split: float,
    seed: int,
) -> str:
    payload = {
        "ds_length": int(ds_length),
        "segment_lengths": [int(x) for x in segment_lengths],
        "stride": int(stride),
        "mapper": mapper,
        "window_size": int(window_size),
        "mapper_params": _to_jsonable(mapper_params),
        "validation_split": float(validation_split),
        "seed": int(seed),
    }
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def _serialize_window(window: npt.NDArray[np.float32]) -> bytes:
    feature = {
        "x": tf.train.Feature(
            bytes_list=tf.train.BytesList(
                value=[
                    tf.io.serialize_tensor(
                        tf.convert_to_tensor(window, dtype=tf.float32)
                    ).numpy()
                ]
            )
        )
    }
    example = tf.train.Example(features=tf.train.Features(feature=feature))
    return example.SerializeToString()


def prepare_segment_window_cache(
    cache_dir: Path,
    ds: npt.NDArray[np.float32],
    segment_lengths: list[int],
    stride: int,
    mapper: MapperFunctionName,
    window_size: int,
    mapper_params: dict,
    validation_split: float,
    seed: int = 42,
) -> WindowCacheInfo:
    cache_dir.mkdir(parents=True, exist_ok=True)
    diagnostics_path = cache_dir / "window_cache_diagnostics.jsonl"
    start_t = time.perf_counter()

    if not segment_lengths:
        raise ValueError("segment_lengths must be non-empty for segment cache")

    ds = np.asarray(ds, dtype=np.float32).reshape(-1)
    if sum(segment_lengths) != int(ds.shape[0]):
        raise ValueError(
            "sum(segment_lengths) must match ds length "
            f"(got {sum(segment_lengths)} vs {int(ds.shape[0])})"
        )

    key = _cache_key(
        ds_length=int(ds.shape[0]),
        segment_lengths=segment_lengths,
        stride=stride,
        mapper=mapper,
        window_size=window_size,
        mapper_params=mapper_params,
        validation_split=validation_split,
        seed=seed,
    )

    meta_path = cache_dir / "meta.json"
    train_path = cache_dir / f"windows_train_{key}.tfrecord"
    val_path = cache_dir / f"windows_val_{key}.tfrecord"

    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            raw_train_path = Path(str(meta.get("train_path", "")))
            train_meta_path = (
                raw_train_path
                if raw_train_path.is_absolute()
                else (cache_dir / raw_train_path.name)
            )

            raw_val = meta.get("val_path")
            raw_val_path = Path(str(raw_val)) if raw_val else None
            val_meta_path: Path | None = None
            if raw_val_path is not None:
                val_meta_path = (
                    raw_val_path
                    if raw_val_path.is_absolute()
                    else (cache_dir / raw_val_path.name)
                )

            if (
                meta.get("format") == "tfrecord"
                and meta.get("key") == key
                and train_meta_path.exists()
                and (val_meta_path is None or val_meta_path.exists())
            ):
                print(
                    "[phase] reusing window cache "
                    f"key={key} cache_dir={cache_dir}"
                )
                append_jsonl(
                    diagnostics_path,
                    "window_cache_hit",
                    key=key,
                    train_path=str(train_meta_path),
                    val_path=str(val_meta_path) if val_meta_path is not None else None,
                    train_count=int(meta["train_count"]),
                    val_count=int(meta["val_count"]),
                    duration_s=time.perf_counter() - start_t,
                )
                return WindowCacheInfo(
                    train_path=train_meta_path,
                    val_path=val_meta_path,
                    sample_shape=tuple(meta["sample_shape"]),
                    train_count=int(meta["train_count"]),
                    val_count=int(meta["val_count"]),
                )
        except Exception:
            pass

    append_jsonl(
        diagnostics_path,
        "window_cache_miss",
        key=key,
        ds_length=int(ds.shape[0]),
        segment_count=len(segment_lengths),
        stride=int(stride),
        window_size=int(window_size),
        mapper=mapper,
        validation_split=float(validation_split),
    )

    seg_window_counts = [
        _count_windows(int(length), stride=stride, window_size=window_size)
        for length in segment_lengths
    ]
    total_windows = int(sum(seg_window_counts))
    if total_windows <= 0:
        raise ValueError("No windows available for cache creation")

    seg_ids = [idx for idx, count in enumerate(seg_window_counts) if count > 0]
    val_seg_ids: set[int] = set()
    if validation_split > 0.0 and seg_ids:
        rng = np.random.default_rng(seed)
        target = max(1, int(round(total_windows * validation_split)))
        for seg_id in rng.permutation(np.asarray(seg_ids)):
            val_seg_ids.add(int(seg_id))
            if sum(seg_window_counts[s] for s in val_seg_ids) >= target:
                break

    if len(val_seg_ids) == len(seg_ids) and seg_ids:
        smallest = min(seg_ids, key=lambda s: seg_window_counts[s])
        val_seg_ids.discard(int(smallest))

    train_count = int(
        sum(
            seg_window_counts[i]
            for i in range(len(seg_window_counts))
            if i not in val_seg_ids
        )
    )
    val_count = int(total_windows - train_count)
    if train_count <= 0:
        raise ValueError("No training windows available after split")

    sample_shape: tuple[int, ...] | None = None
    cursor = 0
    for segment_length in segment_lengths:
        segment = np.asarray(ds[cursor : cursor + segment_length], dtype=np.float32)
        cursor += segment_length
        if segment.shape[0] < window_size:
            continue
        sample_shape = tuple(
            map_window(segment[:window_size], mapper=mapper, **mapper_params).shape
        )
        break
    if sample_shape is None:
        raise ValueError("Could not infer window sample shape")

    train_writer = tf.io.TFRecordWriter(str(train_path))
    val_writer = tf.io.TFRecordWriter(str(val_path)) if val_count > 0 else None

    train_idx = 0
    val_idx = 0
    written_total = 0
    last_progress_total = 0
    last_progress_t = time.perf_counter()
    progress_every = 5000
    cursor = 0
    try:
        for seg_id, segment_length in enumerate(segment_lengths):
            segment = np.asarray(ds[cursor : cursor + segment_length], dtype=np.float32)
            cursor += segment_length
            if segment.shape[0] < window_size:
                continue
            is_val = seg_id in val_seg_ids
            last_start = segment.shape[0] - window_size
            for start in range(0, last_start + 1, stride):
                mapped = map_window(
                    segment[start : start + window_size],
                    mapper=mapper,
                    **mapper_params,
                )
                record = _serialize_window(np.asarray(mapped, dtype=np.float32))
                if is_val and val_writer is not None:
                    val_writer.write(record)
                    val_idx += 1
                else:
                    train_writer.write(record)
                    train_idx += 1
                written_total += 1

                now_t = time.perf_counter()
                if (
                    written_total - last_progress_total >= progress_every
                    or now_t - last_progress_t >= 30.0
                ):
                    elapsed_s = max(now_t - start_t, 1e-9)
                    pct = 100.0 * written_total / max(total_windows, 1)
                    wps = written_total / elapsed_s
                    print(
                        "[phase] cache writing progress "
                        f"{written_total}/{total_windows} ({pct:.1f}%) "
                        f"train={train_idx} val={val_idx} "
                        f"windows_per_s={wps:.1f}"
                    )
                    append_jsonl(
                        diagnostics_path,
                        "window_cache_progress",
                        key=key,
                        written_total=int(written_total),
                        total_windows=int(total_windows),
                        progress_pct=float(pct),
                        train_written=int(train_idx),
                        val_written=int(val_idx),
                        elapsed_s=float(elapsed_s),
                        windows_per_s=float(wps),
                    )
                    last_progress_total = written_total
                    last_progress_t = now_t
    finally:
        train_writer.close()
        if val_writer is not None:
            val_writer.close()

    if train_idx != train_count:
        raise RuntimeError(
            f"train_count mismatch: expected {train_count}, wrote {train_idx}"
        )
    if val_idx != val_count:
        raise RuntimeError(f"val_count mismatch: expected {val_count}, wrote {val_idx}")

    meta = {
        "format": "tfrecord",
        "key": key,
        "train_path": str(train_path.resolve()),
        "val_path": str(val_path.resolve()) if val_count > 0 else None,
        "sample_shape": list(sample_shape),
        "train_count": train_count,
        "val_count": val_count,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    train_bytes = int(
        np.prod((train_count, *sample_shape)) * np.dtype(np.float32).itemsize
    )
    val_bytes = int(np.prod((val_count, *sample_shape)) * np.dtype(np.float32).itemsize)
    append_jsonl(
        diagnostics_path,
        "window_cache_written",
        key=key,
        train_path=str(train_path),
        val_path=str(val_path) if val_count > 0 else None,
        train_count=train_count,
        val_count=val_count,
        sample_shape=list(sample_shape),
        train_mib=bytes_to_mib(train_bytes),
        val_mib=bytes_to_mib(val_bytes),
        total_mib=bytes_to_mib(train_bytes + val_bytes),
        duration_s=time.perf_counter() - start_t,
    )

    return WindowCacheInfo(
        train_path=train_path,
        val_path=val_path if val_count > 0 else None,
        sample_shape=sample_shape,
        train_count=train_count,
        val_count=val_count,
    )
