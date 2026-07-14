"""Baseline tokenizers used by the motor-data pipeline.

This module provides two deterministic baselines that emit pipeline-compatible
integer token ids:

1) ``SimpleBucketingTokenizer``: UCR-like uniform bucketing over a scalar value.
2) ``SAXTokenizer``: SAX word extraction per window, followed by learned
   word->id mapping from training windows.

Both tokenizers can be fit directly from in-memory windows or from the existing
window TFRecord cache.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from statistics import NormalDist
from typing import Iterable, Iterator

import numpy as np


def _iter_tfrecord_window_batches(
    tfrecord_path: Path,
    sample_shape: tuple[int, ...],
    batch_size: int = 4096,
) -> Iterator[np.ndarray]:
    import tensorflow as tf

    feature_spec = {"x": tf.io.FixedLenFeature([], tf.string)}

    def _parse_window(record):
        parsed = tf.io.parse_single_example(record, feature_spec)
        x = tf.io.parse_tensor(parsed["x"], out_type=tf.float32)
        return tf.ensure_shape(x, sample_shape)

    dataset = (
        tf.data.TFRecordDataset(
            [str(Path(tfrecord_path))],
            num_parallel_reads=tf.data.AUTOTUNE,
        )
        .map(_parse_window, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(int(batch_size))
        .prefetch(tf.data.AUTOTUNE)
    )
    for batch in dataset:
        yield np.asarray(batch.numpy(), dtype=np.float32)


class SimpleBucketingTokenizer:
    """Uniform bucket baseline for mapped motor windows.

    The tokenizer reduces each mapped window to a scalar using the window mean,
    then discretizes that scalar using equal-width bins.
    """

    def __init__(
        self,
        n_bins: int = 32,
        min_val: float | None = None,
        max_val: float | None = None,
    ):
        if int(n_bins) <= 1:
            raise ValueError("n_bins must be > 1")
        self.n_bins = int(n_bins)
        self.min_val = float(min_val) if min_val is not None else None
        self.max_val = float(max_val) if max_val is not None else None
        self.bin_edges: np.ndarray | None = None

    def _window_scalar(self, window: np.ndarray) -> float:
        w = np.asarray(window, dtype=np.float32).reshape(-1)
        if w.size == 0:
            return 0.0
        return float(np.mean(w, dtype=np.float32))

    def _fit_from_values(self, values: np.ndarray) -> None:
        arr = np.asarray(values, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            raise ValueError("Cannot fit bucketing tokenizer on empty data")

        lo = float(np.min(arr)) if self.min_val is None else float(self.min_val)
        hi = float(np.max(arr)) if self.max_val is None else float(self.max_val)
        if hi <= lo:
            hi = lo + 1e-6

        edges = np.linspace(lo, hi, self.n_bins + 1, dtype=np.float32)
        edges[-1] += np.float32(1e-6)

        self.min_val = lo
        self.max_val = hi
        self.bin_edges = edges

    def fit(self, data: np.ndarray) -> None:
        self._fit_from_values(np.asarray(data, dtype=np.float32).reshape(-1))

    def fit_windows(self, windows: Iterable[np.ndarray] | np.ndarray) -> None:
        if isinstance(windows, np.ndarray):
            arr = np.asarray(windows, dtype=np.float32)
            if arr.size == 0:
                raise ValueError("Cannot fit bucketing tokenizer on empty windows")
            if arr.ndim == 1:
                arr_vals = arr.reshape(-1)
            else:
                arr_vals = arr.reshape(arr.shape[0], -1).mean(axis=1, dtype=np.float32)
            self._fit_from_values(arr_vals)
            return

        vals: list[float] = [self._window_scalar(window) for window in windows]
        self._fit_from_values(np.asarray(vals, dtype=np.float32))

    def fit_from_tfrecord_cache(
        self,
        train_path: Path,
        sample_shape: tuple[int, ...],
        batch_size: int = 4096,
    ) -> None:
        min_seen = np.inf
        max_seen = -np.inf
        found = False
        for batch in _iter_tfrecord_window_batches(
            tfrecord_path=train_path,
            sample_shape=sample_shape,
            batch_size=batch_size,
        ):
            if batch.size == 0:
                continue
            vals = batch.reshape(batch.shape[0], -1).mean(axis=1, dtype=np.float32)
            min_seen = min(min_seen, float(np.min(vals)))
            max_seen = max(max_seen, float(np.max(vals)))
            found = True

        if not found:
            raise ValueError("No windows found in TFRecord cache for bucketing fit")

        self._fit_from_values(np.asarray([min_seen, max_seen], dtype=np.float32))

    def transform(self, data: np.ndarray) -> np.ndarray:
        if self.bin_edges is None:
            raise ValueError("Tokenizer not fitted. Call fit() first.")
        arr = np.asarray(data, dtype=np.float32).reshape(-1)
        interior_edges = np.asarray(self.bin_edges[1:-1], dtype=np.float32)
        token_ids = np.searchsorted(interior_edges, arr, side="right")
        return np.asarray(token_ids, dtype=np.int32)

    def transform_windows(self, windows: np.ndarray) -> np.ndarray:
        arr = np.asarray(windows, dtype=np.float32)
        if arr.size == 0:
            return np.asarray([], dtype=np.int32)
        if arr.ndim == 1:
            vals = arr.reshape(-1)
        else:
            vals = arr.reshape(arr.shape[0], -1).mean(axis=1, dtype=np.float32)
        return self.transform(vals)

    def transform_from_tfrecord_cache(
        self,
        train_path: Path,
        sample_shape: tuple[int, ...],
        batch_size: int = 4096,
    ) -> np.ndarray:
        out: list[np.ndarray] = []
        for batch in _iter_tfrecord_window_batches(
            tfrecord_path=train_path,
            sample_shape=sample_shape,
            batch_size=batch_size,
        ):
            out.append(self.transform_windows(batch))
        if not out:
            return np.asarray([], dtype=np.int32)
        return np.concatenate(out).astype(np.int32, copy=False)


class SAXTokenizer:
    """SAX word baseline for mapped motor windows.

    Each mapped window is flattened, z-normalized per window, converted to a
    SAX word of ``n_segments`` symbols, then mapped to a token id using a
    vocabulary learned from training windows.
    """

    def __init__(
        self,
        alphabet_size: int = 8,
        n_segments: int = 8,
        max_vocab_size: int | None = None,
    ):
        if int(alphabet_size) <= 1:
            raise ValueError("alphabet_size must be > 1")
        if int(n_segments) <= 0:
            raise ValueError("n_segments must be > 0")

        self.alphabet_size = int(alphabet_size)
        self.n_segments = int(n_segments)
        self.max_vocab_size = (
            int(max_vocab_size) if max_vocab_size is not None else None
        )

        probs = np.linspace(0.0, 1.0, self.alphabet_size + 1, dtype=np.float64)[1:-1]
        nd = NormalDist(mu=0.0, sigma=1.0)
        self.breakpoints = np.asarray([nd.inv_cdf(float(p)) for p in probs])

        self.word_to_id: dict[tuple[int, ...], int] = {}
        self.unknown_token_id: int | None = None

    def _z_normalize(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return arr
        mu = float(np.mean(arr, dtype=np.float32))
        sigma = float(np.std(arr, dtype=np.float32))
        if sigma <= 1e-8:
            return np.zeros_like(arr, dtype=np.float32)
        return (arr - mu) / np.float32(sigma)

    def _paa(self, x: np.ndarray) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return np.zeros((self.n_segments,), dtype=np.float32)

        n = int(arr.shape[0])
        if n % self.n_segments == 0:
            return arr.reshape(self.n_segments, -1).mean(axis=1, dtype=np.float32)

        pad_len = int(self.n_segments - (n % self.n_segments))
        padded = np.pad(arr, (0, pad_len), mode="edge")
        return padded.reshape(self.n_segments, -1).mean(axis=1, dtype=np.float32)

    def _window_to_word(self, window: np.ndarray) -> tuple[int, ...]:
        z = self._z_normalize(window)
        paa = self._paa(z)
        symbols = np.searchsorted(self.breakpoints, paa, side="right")
        return tuple(int(x) for x in symbols.tolist())

    def _fit_vocab_from_counter(self, counter: Counter[tuple[int, ...]]) -> None:
        items = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))

        if self.max_vocab_size is not None:
            # Reserve one token slot for unknown so all emitted token ids remain
            # within [0, max_vocab_size - 1].
            vocab_cap = max(1, int(self.max_vocab_size))
            known_cap = max(0, vocab_cap - 1)
            items = items[:known_cap]

        self.word_to_id = {word: idx for idx, (word, _count) in enumerate(items)}

        if self.max_vocab_size is not None:
            vocab_cap = max(1, int(self.max_vocab_size))
            self.unknown_token_id = min(int(len(self.word_to_id)), vocab_cap - 1)
        else:
            self.unknown_token_id = int(len(self.word_to_id))

    def fit_windows(self, windows: Iterable[np.ndarray] | np.ndarray) -> None:
        counter: Counter[tuple[int, ...]] = Counter()

        if isinstance(windows, np.ndarray):
            arr = np.asarray(windows, dtype=np.float32)
            if arr.ndim == 1:
                counter.update([self._window_to_word(arr)])
            else:
                for row in arr:
                    counter.update([self._window_to_word(row)])
        else:
            for window in windows:
                counter.update([self._window_to_word(window)])

        if not counter:
            raise ValueError("Cannot fit SAX tokenizer on empty windows")
        self._fit_vocab_from_counter(counter)

    def fit_from_tfrecord_cache(
        self,
        train_path: Path,
        sample_shape: tuple[int, ...],
        batch_size: int = 2048,
    ) -> None:
        counter: Counter[tuple[int, ...]] = Counter()
        for batch in _iter_tfrecord_window_batches(
            tfrecord_path=train_path,
            sample_shape=sample_shape,
            batch_size=batch_size,
        ):
            for row in np.asarray(batch, dtype=np.float32):
                counter.update([self._window_to_word(row)])

        if not counter:
            raise ValueError("No windows found in TFRecord cache for SAX fit")
        self._fit_vocab_from_counter(counter)

    def transform_windows(self, windows: np.ndarray) -> np.ndarray:
        if not self.word_to_id:
            raise ValueError("Tokenizer not fitted. Call fit_windows() first.")

        arr = np.asarray(windows, dtype=np.float32)
        if arr.size == 0:
            return np.asarray([], dtype=np.int32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)

        unk = int(self.unknown_token_id if self.unknown_token_id is not None else 0)
        out = np.empty((arr.shape[0],), dtype=np.int32)
        for i, row in enumerate(arr):
            word = self._window_to_word(row)
            out[i] = int(self.word_to_id.get(word, unk))
        return out

    def transform_from_tfrecord_cache(
        self,
        train_path: Path,
        sample_shape: tuple[int, ...],
        batch_size: int = 2048,
    ) -> np.ndarray:
        out: list[np.ndarray] = []
        for batch in _iter_tfrecord_window_batches(
            tfrecord_path=train_path,
            sample_shape=sample_shape,
            batch_size=batch_size,
        ):
            out.append(self.transform_windows(batch))
        if not out:
            return np.asarray([], dtype=np.int32)
        return np.concatenate(out).astype(np.int32, copy=False)
