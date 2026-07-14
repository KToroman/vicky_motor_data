"""Training callbacks for VQ-VAE"""

from typing import Optional, Tuple

import keras
import numpy as np
import numpy.typing as npt
from sklearn.cluster import KMeans

from .models.layers.quantizer_layer import QuantizerLayer


class TrainingModeCallback(keras.callbacks.Callback):
    """Manages codebook activation and periodic reestimation via k-means"""

    def __init__(
        self,
        model: keras.Model,
        warmup_epochs: int,
        reestimate_interval: int,
        stop_reestimation: int,
        warmup_patience: Optional[int] = None,
        warmup_min_delta: float = 1e-4,
        warmup_start_from_epoch: int = 0,
        reestimation_patience: Optional[int] = None,
        reestimation_min_delta: float = 1e-4,
        early_stopping_callback: Optional[
            keras.callbacks.EarlyStopping
        ] = None,
        baseline_callback: Optional["BaselineForEarlyStoppingCallback"] = None,
    ):
        super().__init__()
        self.vqvae_model = model
        self.warmup_epochs = warmup_epochs
        self.reestimate_interval = reestimate_interval
        self.reestimation_count = 0
        self.stop_reestimation = stop_reestimation

        self.warmup_patience = warmup_patience
        self.warmup_min_delta = warmup_min_delta
        self.warmup_start_from_epoch = warmup_start_from_epoch
        self._warmup_best = float("inf")
        self._warmup_wait = 0

        self.reestimation_patience = reestimation_patience
        self.reestimation_min_delta = reestimation_min_delta
        self._reestimation_best = float("inf")
        self._reestimation_wait = 0

        self.early_stopping_callback = early_stopping_callback
        self.baseline_callback = baseline_callback

    def _end_warmup_early(self, epoch):
        offset = self.warmup_epochs - epoch
        self.warmup_epochs = epoch
        self.stop_reestimation = max(
            self.stop_reestimation - offset, epoch + 1
        )

        if self.early_stopping_callback is not None:
            self.early_stopping_callback.start_from_epoch = max(
                self.early_stopping_callback.start_from_epoch - offset,
                epoch + 1,
            )

        if self.baseline_callback is not None:
            self.baseline_callback.warmup_epochs = epoch

    def _end_reestimation_early(self, epoch):
        offset = self.stop_reestimation - epoch
        self.stop_reestimation = epoch

        if self.early_stopping_callback is not None:
            self.early_stopping_callback.start_from_epoch = max(
                self.early_stopping_callback.start_from_epoch - offset,
                epoch + 1,
            )

    def on_epoch_end(self, epoch, logs=None):
        q_layer: QuantizerLayer = self.vqvae_model.get_layer("quantizer_layer")
        embeddings = q_layer.embedding_buffer.value.numpy()

        if logs is not None:
            logs["embeddings_size"] = embeddings.shape[0]
            logs["embeddings_mean"] = np.mean(embeddings)
            logs["embeddings_std"] = np.std(embeddings)

        # Check for early warmup stopping
        if (
            epoch < self.warmup_epochs
            and self.warmup_patience is not None
            and epoch >= self.warmup_start_from_epoch
        ):
            val_loss = logs.get("val_loss") if logs else None
            if val_loss is not None:
                if val_loss < self._warmup_best - self.warmup_min_delta:
                    self._warmup_best = val_loss
                    self._warmup_wait = 0
                else:
                    self._warmup_wait += 1
                    if self._warmup_wait >= self.warmup_patience:
                        self._end_warmup_early(epoch)

        if epoch == self.warmup_epochs:
            q_layer.be_active.assign(True)

        # Check for early reestimation stopping
        if (
            self.warmup_epochs < epoch < self.stop_reestimation
            and self.reestimation_patience is not None
        ):
            val_loss = logs.get("val_loss") if logs else None
            if val_loss is not None:
                if (
                    val_loss
                    < self._reestimation_best - self.reestimation_min_delta
                ):
                    self._reestimation_best = val_loss
                    self._reestimation_wait = 0
                else:
                    self._reestimation_wait += 1
                    if self._reestimation_wait >= self.reestimation_patience:
                        self._end_reestimation_early(epoch)

        should_reestimate = (
            self.warmup_epochs <= epoch < self.stop_reestimation
            and (epoch - self.warmup_epochs) % self.reestimate_interval == 0
        )

        if should_reestimate and epoch >= self.warmup_epochs:
            self._reestimate_codebook(embeddings, q_layer)

        if epoch >= self.warmup_epochs:
            q_layer.be_active.assign(True)

    def _reestimate_codebook(
        self, embeddings: np.ndarray, q_layer: QuantizerLayer
    ):
        if len(embeddings) < q_layer.num_embeddings:
            print(
                f"Not enough embeddings: {len(embeddings)} < {q_layer.num_embeddings}"
            )
            return

        kmeans = KMeans(
            n_clusters=q_layer.num_embeddings,
            init=q_layer.embeddings.numpy(),
            n_init=1,
            max_iter=700,
        )
        kmeans.fit(embeddings)
        q_layer.set_codebook(kmeans.cluster_centers_.astype("float32"))
        self.reestimation_count += 1


class DiagnosticsCallback(keras.callbacks.Callback):
    """Logs encoder and codebook statistics"""

    def __init__(
        self,
        model: keras.Model,
        data_dims: Tuple[int, ...],
        validation_data=None,
        log_every_n_epochs: int = 1,
        beta_commitment: float = 0.25,
        codebook_lr_factor: float = 0.06,
    ):
        super().__init__()
        self.vqvae_model = model
        self.validation_data = validation_data
        self.log_every_n_epochs = log_every_n_epochs
        self.data_dims = data_dims
        self.beta_commitment = beta_commitment
        self.codebook_lr_factor = codebook_lr_factor

    def compute_stats_from_batch(self, q_layer: QuantizerLayer, batch_data):
        latent_layer = self.vqvae_model.get_layer("latent")
        encoder_model = keras.Model(
            inputs=self.vqvae_model.input,
            outputs=latent_layer.output,
        )
        encoded = encoder_model(batch_data, training=False)

        encoding_indices, distances = q_layer.compute_distances(encoded)
        indices_np: npt.NDArray = keras.ops.convert_to_numpy(encoding_indices)  # type: ignore
        distances_np: npt.NDArray = keras.ops.convert_to_numpy(distances)  # type: ignore

        counts = np.bincount(indices_np, minlength=q_layer.num_embeddings)
        used_codes = np.sum(counts > 0)

        return {
            "unique_codes_this_batch": len(np.unique(indices_np)),
            "used_codes": used_codes,
            "total_codes": q_layer.num_embeddings,
            "utilization": used_codes / q_layer.num_embeddings,
            "mean_distance": np.mean(distances_np),
            "mean_distance_per_dim": (
                np.mean(distances_np) / q_layer.embedding_dim
            ),
        }

    def on_epoch_end(self, epoch, logs=None):
        if epoch % self.log_every_n_epochs != 0:
            return

        if logs is not None:
            self._add_scaled_losses(logs)

        q_layer: QuantizerLayer = self.vqvae_model.get_layer("quantizer_layer")
        embeddings = q_layer.embedding_buffer.value.numpy()

        out_encoder = ""
        out_codebook = ""

        if len(embeddings) > 0:
            out_encoder = (
                f"Encoder output stats:\n"
                f"  Mean: {np.mean(embeddings):.4f}\n"
                f"  Std: {np.std(embeddings):.4f}\n"
                f"  Range: [{np.min(embeddings):.4f}, {np.max(embeddings):.4f}]\n"
            )

        if q_layer.be_active.value and self.validation_data is not None:
            batch_size = min(512, len(self.validation_data))
            val_batch = self.validation_data[:batch_size]
            usage_stats = self.compute_stats_from_batch(q_layer, val_batch)
            out_codebook = (
                f"Codebook usage:\n"
                f"  Unique codes: {usage_stats['unique_codes_this_batch']}/{usage_stats['total_codes']}\n"
                f"  Utilization: {usage_stats['utilization']:.2%}\n"
                f"  Mean distance: {usage_stats['mean_distance']:.4f}\n"
            )
            if logs:
                logs.update(usage_stats)

    def _add_scaled_losses(self, logs):
        if "commitment_loss" in logs:
            logs["scaled_commitment_loss"] = (
                logs["commitment_loss"] * self.beta_commitment
            )
        if "codebook_loss" in logs:
            logs["scaled_codebook_loss"] = (
                logs["codebook_loss"] * self.codebook_lr_factor
            )
        if "val_commitment_loss" in logs:
            logs["val_scaled_commitment_loss"] = (
                logs["val_commitment_loss"] * self.beta_commitment
            )
        if "val_codebook_loss" in logs:
            logs["val_scaled_codebook_loss"] = (
                logs["val_codebook_loss"] * self.codebook_lr_factor
            )


class BaselineForEarlyStoppingCallback(keras.callbacks.Callback):
    """Sets early stopping baseline after warmup period"""

    def __init__(
        self,
        warmup_epochs: int,
        early_stopping_callback: keras.callbacks.EarlyStopping,
        monitor: str = "val_loss",
    ):
        super().__init__()
        self.monitor = monitor
        self.warmup_epochs = warmup_epochs
        self.early_stopping_callback = early_stopping_callback

    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            return

        if epoch == self.warmup_epochs + 2:
            baseline = logs[self.monitor]
            self.early_stopping_callback.baseline = baseline
