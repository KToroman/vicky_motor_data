"""Model compilation utilities"""

from functools import reduce
from operator import mul
from typing import Any, Dict, Tuple

import keras
import keras.ops as ops
from keras import layers

from ..config import Config
from .layers.quantizer_layer import QuantizerLayer


def wasserstein_loss(y_true, y_pred):
    """
    Wasserstein distance for discrete 1D distributions.
    Equals L1 distance between CDFs.
    """
    cdf_true = ops.cumsum(y_true, axis=-1)
    cdf_pred = ops.cumsum(y_pred, axis=-1)
    return ops.mean(ops.sum(ops.abs(cdf_true - cdf_pred), axis=-1))


LOSS_MAP = {
    "mse": keras.losses.MeanSquaredError(name="mse", reduction="mean"),
    "kl": keras.losses.KLDivergence(name="kl_divergence"),
    "wasserstein": wasserstein_loss,
    "bce": keras.losses.BinaryCrossentropy(name="bce", from_logits=False),
    "mae": keras.losses.MeanAbsoluteError(
        name="mae", reduction="sum_over_batch_size"
    ),
}

OPTIMIZER_MAP = {
    "adam": keras.optimizers.Adam,
    "adamw": keras.optimizers.AdamW,
    "rmsprop": keras.optimizers.RMSprop,
}


def build_model(config: Config) -> keras.Model:
    """Build and compile a VQ-VAE model from config"""
    model = build_vqvae(
        data_dims=config.model.data_dims,
        codebook_size=config.model.codebook_size,
        layer_count=config.model.layer_count,
        dropout_rate=config.model.dropout_rate,
        buffer_capacity=config.model.buffer_capacity or 10_000,
    )

    compile_model(model, config)
    return model


def compile_model(model: keras.Model, config: Config):
    """Compile model with optimizer and losses from config"""
    opt_config = config.training.optimizer

    OptimizerClass = OPTIMIZER_MAP.get(
        opt_config.name.lower(), keras.optimizers.RMSprop
    )

    optimizer = OptimizerClass(
        learning_rate=opt_config.learning_rate, **opt_config.kwargs
    )

    if opt_config.name.lower() == "adamw":
        optimizer.exclude_from_weight_decay = ["codebook"]

    reconstruction_loss = LOSS_MAP.get(opt_config.reconstruction_loss.lower())
    if reconstruction_loss is None:
        raise ValueError(f"Unknown loss: {opt_config.reconstruction_loss}")

    model.compile(
        optimizer=optimizer,
        loss=(reconstruction_loss, LOSS_MAP["mae"], LOSS_MAP["mae"], None),
        loss_weights=[
            1.0,
            opt_config.beta_commitment,
            opt_config.codebook_lr_factor,
            0.0,
        ],
    )


def build_vqvae(
    data_dims: Tuple[int, ...],
    codebook_size: int,
    layer_count: int,
    dropout_rate: float = 0.01,
    buffer_capacity: int = 10_000,
    use_cdf_layer: bool = False,
) -> keras.Model:
    """
    Build a dense VQ-VAE model.

    Args:
        data_dims: Shape of input data (e.g. (94,) or (64, 2)).
        codebook_size: Number of codebook entries.
        layer_count: Number of dense layers in encoder and decoder (min 1).
        dropout_rate: Dropout rate for regularization.
        buffer_capacity: Capacity of embedding buffer for codebook reestimation.
        use_cdf_layer: If True, apply a CDF layer after the decoder to enforce
            monotonicity along the last axis. Requires data_dims to be 2D
            (num_timeslices, num_bins).

    Returns:
        Keras Model with outputs:
        (reconstruction, commitment_loss, codebook_loss, encoding_indices).
    """
    n_enc = max(1, layer_count)
    n_dec = max(1, layer_count)

    output_dim = reduce(mul, data_dims)
    hidden_dim = output_dim

    inputs = keras.Input(shape=data_dims, name="inputs")

    # Flatten if multi-dimensional
    if len(data_dims) > 1:
        x = layers.Flatten(name="flatten")(inputs)
    else:
        x = inputs

    # ── Encoder ──────────────────────────────────────────────────────────
    for i in range(n_enc):
        x = layers.Dense(
            hidden_dim, activation="relu", name=f"encoder_dense_{i + 1}"
        )(x)
        x = layers.Dropout(dropout_rate, name=f"encoder_dropout_{i + 1}")(x)

    latent = layers.Dense(hidden_dim, name="latent")(x)

    # ── Quantizer ────────────────────────────────────────────────────────
    quantized, commitment_loss, codebook_loss, encoding_indices = (
        QuantizerLayer(
            num_embeddings=codebook_size,
            embedding_dim=hidden_dim,
            buffer_capacity=buffer_capacity,
            name="quantizer_layer",
        )(latent)
    )

    commitment_loss = layers.Identity(name="commitment")(commitment_loss)
    codebook_loss = layers.Identity(name="codebook")(codebook_loss)

    # ── Decoder ──────────────────────────────────────────────────────────
    x = quantized
    for i in range(n_dec):
        x = layers.Dense(
            hidden_dim, activation="relu", name=f"decoder_dense_{i + 1}"
        )(x)
        x = layers.Dropout(dropout_rate, name=f"decoder_dropout_{i + 1}")(x)

    x = layers.Dense(
        output_dim, name="reconstruction_dense", activation="linear"
    )(x)

    reconstruction = layers.Reshape(data_dims, name="reconstruction")(x)

    encoding_indices = layers.Identity(name="codebook_indices")(
        encoding_indices
    )

    return keras.Model(
        inputs=inputs,
        outputs=[
            reconstruction,
            commitment_loss,
            codebook_loss,
            encoding_indices,
        ],
        name="vqvae_dense",
    )
