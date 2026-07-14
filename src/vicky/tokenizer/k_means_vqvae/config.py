"""Unified configuration for VQ-VAE training"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from keras import ops

from vicky.config import ExperimentOptions, VQVAEParams


@dataclass
class ModelConfig:
    """Model architecture configuration"""

    data_dims: Tuple[int, ...] = (28, 28)
    codebook_size: int = 128
    layer_count: int = 3
    dropout_rate: float = 0.05
    buffer_capacity: Optional[int] = None
    use_cdf_layer: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "data_dims": self.data_dims,
            "codebook_size": self.codebook_size,
            "layer_count": self.layer_count,
            "dropout_rate": self.dropout_rate,
            "buffer_capacity": self.buffer_capacity,
            "use_cdf_layer": self.use_cdf_layer,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelConfig":
        data = data.copy()
        data["data_dims"] = tuple(data["data_dims"])
        return cls(**data)


@dataclass
class OptimizerConfig:
    """Optimizer configuration"""

    name: str = "rmsprop"
    learning_rate: float = 0.001
    beta_commitment: float = 0.25
    codebook_lr_factor: float = 0.06
    reconstruction_loss: str = "mae"
    kwargs: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if "centered" not in self.kwargs and self.name.lower() == "rmsprop":
            self.kwargs["centered"] = True

    def to_dict(self) -> Dict[str, Any]:
        lr = self.learning_rate
        return {
            "name": self.name,
            "learning_rate": lr,
            "beta_commitment": self.beta_commitment,
            "codebook_lr_factor": self.codebook_lr_factor,
            "reconstruction_loss": self.reconstruction_loss,
        }


@dataclass
class TrainingConfig:
    """Training hyperparameters"""

    epochs: int = 2000
    batch_size: int = 32
    warmup_epochs: int = 40
    stop_reestimation: int = 120
    reestimate_every: int = 1
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    warmup_patience: Optional[int] = 8
    warmup_min_delta: float = 1e-4
    warmup_start_from_epoch: int = 40
    reestimation_patience: Optional[int] = 8
    reestimation_min_delta: float = 1e-4

    def to_dict(self) -> Dict[str, Any]:
        return {
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "warmup_epochs": self.warmup_epochs,
            "stop_reestimation": self.stop_reestimation,
            "reestimate_every": self.reestimate_every,
            "optimizer": self.optimizer.to_dict(),
            "warmup_patience": self.warmup_patience,
            "warmup_min_delta": self.warmup_min_delta,
            "warmup_start_from_epoch": self.warmup_start_from_epoch,
            "reestimation_patience": self.reestimation_patience,
            "reestimation_min_delta": self.reestimation_min_delta,
        }


@dataclass
class DataConfig:
    """Data loading configuration"""

    num_timeslices: int = 64
    timeslice_size: int = 10
    stride: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "num_timeslices": self.num_timeslices,
            "timeslice_size": self.timeslice_size,
            "stride": self.stride,
        }


@dataclass
class LoggingConfig:
    """Logging and saving configuration"""

    base_save_dir: str | Path
    log_every_n_epochs: int = 10
    experiment_name: str = "vqvae"

    @property
    def save_path(self) -> str | Path:
        return f"{self.base_save_dir}/model.keras"

    @property
    def dataset_metadata_path(self) -> str | Path:
        return f"{self.base_save_dir}/dataset_metadata.json"

    @property
    def training_config_path(self) -> str | Path:
        return f"{self.base_save_dir}/training_config.json"

    @property
    def model_summary_path(self) -> str | Path:
        return f"{self.base_save_dir}/model_summary.txt"

    @property
    def specs_path(self) -> str | Path:
        """Legacy path for backward-compat reading of old model dirs."""
        return f"{self.base_save_dir}/specs.txt"


@dataclass
class Config:
    """Complete configuration for VQ-VAE training"""

    model: ModelConfig
    training: TrainingConfig
    data: DataConfig
    logging: LoggingConfig


# =============================================================================
# Preset configurations
# =============================================================================


def raw_config(experiment_params: ExperimentOptions) -> Config:
    """Configuration for raw time series windows"""
    window_size = experiment_params.vqvae_options.window_size
    data_dims = (window_size, 1)
    vqvae_opts = experiment_params.vqvae_options
    learning_rate = (
        float(vqvae_opts.tokenizer_learning_rate)
        if vqvae_opts.tokenizer_learning_rate is not None
        else 0.0001
    )
    batch_size = (
        int(vqvae_opts.tokenizer_batch_size)
        if vqvae_opts.tokenizer_batch_size is not None
        else 32
    )
    if learning_rate <= 0.0:
        raise ValueError("tokenizer_learning_rate must be > 0 when provided")
    if batch_size <= 0:
        raise ValueError("tokenizer_batch_size must be > 0 when provided")
    return Config(
        model=ModelConfig(
            data_dims=data_dims,
            codebook_size=vqvae_opts.vocabulary_size,
            layer_count=vqvae_opts.layer_count,
            dropout_rate=vqvae_opts.dropout_rate,
            buffer_capacity=10000,
        ),
        training=TrainingConfig(
            epochs=5000,
            warmup_epochs=20,
            stop_reestimation=35,
            optimizer=OptimizerConfig(
                beta_commitment=0.25,
                codebook_lr_factor=0.01,
                reconstruction_loss="mse",
                learning_rate=learning_rate,
            ),
            reestimate_every=1,
            batch_size=batch_size,
            reestimation_patience=8,
            reestimation_min_delta=1e-4,
            warmup_patience=8,
            warmup_min_delta=1e-4,
        ),
        data=DataConfig(
            num_timeslices=window_size,
            timeslice_size=1,
        ),
        logging=LoggingConfig(
            log_every_n_epochs=5,
            base_save_dir=Path(experiment_params.custom_state),
        ),
    )


def ucr_mean_std_config(
    experiment_params: ExperimentOptions,
    num_timeslices: int = 64,
    timeslice_size: int = 10,
) -> Config:
    """Configuration for UCR with mean/std representation"""
    data_dims = (num_timeslices * 2,)
    vqvae_opts = experiment_params.vqvae_options
    learning_rate = (
        float(vqvae_opts.tokenizer_learning_rate)
        if vqvae_opts.tokenizer_learning_rate is not None
        else 0.0001
    )
    batch_size = (
        int(vqvae_opts.tokenizer_batch_size)
        if vqvae_opts.tokenizer_batch_size is not None
        else 32
    )
    if learning_rate <= 0.0:
        raise ValueError("tokenizer_learning_rate must be > 0 when provided")
    if batch_size <= 0:
        raise ValueError("tokenizer_batch_size must be > 0 when provided")
    return Config(
        model=ModelConfig(
            data_dims=data_dims,
            codebook_size=vqvae_opts.vocabulary_size,
            layer_count=vqvae_opts.layer_count,
            dropout_rate=vqvae_opts.dropout_rate,
            buffer_capacity=10000,
        ),
        training=TrainingConfig(
            epochs=5000,
            warmup_epochs=40,
            stop_reestimation=70,
            optimizer=OptimizerConfig(
                beta_commitment=0.25,
                codebook_lr_factor=0.01,
                reconstruction_loss="mae",
                learning_rate=learning_rate,
            ),
            reestimate_every=1,
            batch_size=batch_size,
            reestimation_patience=8,
            reestimation_min_delta=1e-4,
            warmup_patience=8,
            warmup_min_delta=1e-4,
        ),
        data=DataConfig(
            num_timeslices=num_timeslices,
            timeslice_size=timeslice_size,
        ),
        logging=LoggingConfig(
            log_every_n_epochs=5,
            base_save_dir=experiment_params.custom_state,
        ),
    )


def cdf_image_config(
    experiment_params: ExperimentOptions,
    num_timeslices: int = 64,
    num_bins: int = 16,
) -> Config:
    """Configuration for CDF-image representation of windows.

    The input is a flattened CDF image of shape (num_timeslices * num_bins,).
    A CDF layer is applied after the decoder to enforce monotonicity along
    the bins axis.
    """
    data_dims = (num_timeslices, num_bins)
    vqvae_opts = experiment_params.vqvae_options
    learning_rate = (
        float(vqvae_opts.tokenizer_learning_rate)
        if vqvae_opts.tokenizer_learning_rate is not None
        else 0.0001
    )
    batch_size = (
        int(vqvae_opts.tokenizer_batch_size)
        if vqvae_opts.tokenizer_batch_size is not None
        else 640
    )
    if learning_rate <= 0.0:
        raise ValueError("tokenizer_learning_rate must be > 0 when provided")
    if batch_size <= 0:
        raise ValueError("tokenizer_batch_size must be > 0 when provided")
    return Config(
        model=ModelConfig(
            data_dims=data_dims,
            codebook_size=vqvae_opts.vocabulary_size,
            layer_count=vqvae_opts.layer_count,
            dropout_rate=vqvae_opts.dropout_rate,
            buffer_capacity=30000,
        ),
        training=TrainingConfig(
            epochs=5000,
            warmup_epochs=180,
            stop_reestimation=280,
            optimizer=OptimizerConfig(
                beta_commitment=0.25,
                codebook_lr_factor=0.01,
                reconstruction_loss="mae",
                learning_rate=learning_rate,
            ),
            reestimate_every=1,
            batch_size=batch_size,
            reestimation_patience=4,  # changed from 20
            reestimation_min_delta=1e-4,
            warmup_patience=4,
            warmup_min_delta=1e-4,
        ),
        data=DataConfig(
            num_timeslices=num_timeslices,
            timeslice_size=1,
        ),
        logging=LoggingConfig(
            log_every_n_epochs=1,
            base_save_dir=Path(experiment_params.custom_state),
        ),
    )
