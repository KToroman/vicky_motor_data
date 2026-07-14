"""Training utilities for VQ-VAE"""

import os
import shutil
import time
from pathlib import Path
from typing import Any, Tuple

import keras
import keras.callbacks as callb
import numpy as np
import tensorflow as tf

from ...diagnostics import append_jsonl
from .callbacks import BaselineForEarlyStoppingCallback, TrainingModeCallback
from .config import Config


class TimingDiagnosticsCallback(callb.Callback):
    def __init__(self, diagnostics_path: str) -> None:
        super().__init__()
        self.diagnostics_path = diagnostics_path
        self._epoch_start = 0.0
        self._batch_count = 0

    def on_epoch_begin(self, epoch, logs=None):
        self._epoch_start = time.perf_counter()
        self._batch_count = 0

    def on_train_batch_end(self, batch, logs=None):
        self._batch_count += 1

    def on_epoch_end(self, epoch, logs=None):
        epoch_s = time.perf_counter() - self._epoch_start
        append_jsonl(
            Path(self.diagnostics_path),
            "kmeans_epoch_timing",
            epoch=int(epoch),
            epoch_duration_s=epoch_s,
            batch_count=int(self._batch_count),
            avg_batch_s=(
                (epoch_s / self._batch_count) if self._batch_count > 0 else None
            ),
            loss=(
                float(logs.get("loss"))
                if logs and logs.get("loss") is not None
                else None
            ),
            val_loss=(
                float(logs.get("val_loss"))
                if logs and logs.get("val_loss") is not None
                else None
            ),
        )


@tf.autograph.experimental.do_not_convert
def _to_kmeans_targets(x):
    return x, (x, 0, 0, 0)


def _make_targets(data: tf.data.Dataset) -> tf.data.Dataset:
    """Build the (reconstruction_target, commitment, codebook, indices) target tuple."""
    return data.map(_to_kmeans_targets)


def setup_directories(base_save_dir: str):
    """Create clean save directory"""
    if os.path.exists(base_save_dir):
        shutil.rmtree(base_save_dir)
    os.makedirs(base_save_dir, exist_ok=False)


# def print_layer_shapes(model: keras.Model, data_dims: tuple):
#     """Print shapes at each layer of the model."""
#     import tensorflow as tf

#     w = 36

#     for layer in model.layers:
#         output_shape = layer.output.shape if hasattr(layer.output, "shape") else "?"


def create_callbacks(config: Config, model: keras.Model, validation_data) -> list:
    """Create training callbacks"""
    early_stop = callb.EarlyStopping(
        monitor="val_loss",
        patience=5,
        start_from_epoch=config.training.stop_reestimation + 10,
        restore_best_weights=True,
        min_delta=1e-4,  # type: ignore
    )

    initial_lr = config.training.optimizer.learning_rate

    def lr_schedule(epoch, lr):
        warmup = config.training.warmup_epochs
        stop_reest = config.training.stop_reestimation

        if epoch < warmup:
            if epoch < warmup // 2:
                return lr
            else:
                return lr * 0.95

        elif epoch == warmup:
            # Quantization starts
            return initial_lr * 0.8

        elif epoch < stop_reest:
            # Encoder must adapt after each k-means reestimation
            return lr * 0.995

        else:
            return lr * 0.99

    baseline = BaselineForEarlyStoppingCallback(
        warmup_epochs=config.training.warmup_epochs,
        early_stopping_callback=early_stop,
        monitor="val_loss",
    )
    os.makedirs(f"{config.logging.base_save_dir}/tokenizer_train_log", exist_ok=True)
    diagnostics_path = (
        f"{config.logging.base_save_dir}/tokenizer_train_log/training_diagnostics.jsonl"
    )
    return [
        TrainingModeCallback(
            model=model,
            warmup_epochs=config.training.warmup_epochs,
            reestimate_interval=config.training.reestimate_every,
            stop_reestimation=config.training.stop_reestimation,
            warmup_patience=config.training.warmup_patience,
            warmup_min_delta=config.training.warmup_min_delta,
            warmup_start_from_epoch=config.training.warmup_start_from_epoch,
            reestimation_patience=config.training.reestimation_patience,
            reestimation_min_delta=config.training.reestimation_min_delta,
            early_stopping_callback=early_stop,
            baseline_callback=baseline,
        ),
        # lr_scheduler,
        early_stop,
        callb.TensorBoard(
            log_dir=f"{config.logging.base_save_dir}/tokenizer_train_log",
            update_freq="epoch",
        ),
        TimingDiagnosticsCallback(diagnostics_path=diagnostics_path),
        baseline,
    ]


def train_model(
    model: keras.Model,
    config: Config,
    train_data: tf.data.Dataset,
    validation_data: tf.data.Dataset,
) -> Tuple[keras.Model, Any]:
    """
    Train a VQ-VAE model.

    Args:
        config: Training configuration
        train_data: Training data as numpy array of shape (n_samples, ...)
        validation_data: Validation data as numpy array of shape (n_samples, ...)

    Returns:
        Tuple of (trained_model, history)
    """
    # setup_directories(config.logging.base_save_dir)

    model.summary(expand_nested=True)
    # print_layer_shapes(model, config.model.data_dims)

    diagnostics_path = Path(config.logging.base_save_dir) / "diagnostics.jsonl"
    append_jsonl(
        diagnostics_path,
        "kmeans_train_start",
        batch_size=int(config.training.batch_size),
        epochs=int(config.training.epochs),
    )
    print(
        "[phase] starting training "
        f"tokenizer=k_means epochs={int(config.training.epochs)} "
        f"batch_size={int(config.training.batch_size)}"
    )

    callbacks = create_callbacks(config, model, validation_data)

    train_ds = _make_targets(train_data)
    val_ds = _make_targets(validation_data)

    train_cardinality = tf.data.experimental.cardinality(train_ds)
    train_batches = int(train_cardinality.numpy())
    if train_batches == tf.data.experimental.UNKNOWN_CARDINALITY:
        raise ValueError(
            "Training dataset cardinality is unknown; make sure the input "
            "dataset has asserted cardinality before calling train_model"
        )
    if train_batches == tf.data.experimental.INFINITE_CARDINALITY:
        raise ValueError(
            "Training dataset cardinality is infinite before repeat(); "
            "this indicates the input dataset was already repeated"
        )

    if train_batches <= 0:
        raise ValueError("Training dataset is empty after batching")

    steps_per_epoch = train_batches
    shuffle_buffer = max(256, min(train_batches, 2048))

    train_pipe = train_ds.shuffle(
        shuffle_buffer,
        reshuffle_each_iteration=True,
    ).prefetch(tf.data.AUTOTUNE)
    val_pipe = val_ds.prefetch(tf.data.AUTOTUNE)

    append_jsonl(
        diagnostics_path,
        "kmeans_tfdata_pipeline_ready",
        train_element_spec=str(train_pipe.element_spec),
        val_element_spec=str(val_pipe.element_spec),
        train_batches=train_batches,
        steps_per_epoch=steps_per_epoch,
        shuffle_buffer=shuffle_buffer,
    )

    fit_t0 = time.perf_counter()
    history = model.fit(
        train_pipe,
        epochs=config.training.epochs,
        validation_data=val_pipe,
        steps_per_epoch=steps_per_epoch,
        callbacks=callbacks,
        verbose=0,  # type: ignore
    )
    append_jsonl(
        diagnostics_path,
        "kmeans_fit_complete",
        duration_s=time.perf_counter() - fit_t0,
        epochs_ran=len(history.history.get("loss", [])),
    )
    print("[phase] finished training tokenizer=k_means")

    return model, history
