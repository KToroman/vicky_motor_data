"""Model compilation utilities"""

from functools import reduce
from math import ceil
from operator import mul
from typing import Any, Dict, Tuple

import keras
import keras.ops as ops
from keras import layers

from ..config import Config
from .decoder import DecoderCNN
from .encoder import EncoderCNN
from .layers.cdf_layer import CDFLayer
from .layers.quantizer_layer import QuantizerLayer


def _cnn_hidden_dims(
    layer_count: int, data_dims: Tuple[int, ...], base_filters: int = 32
) -> Tuple[int, ...]:
    """Generate filter counts in a monotonic (AlexNet-like) pattern.

    Filters increase with depth, e.g. ``(32, 64, 128, 256, 512)`` for 5 layers.
    The layer count is capped so that spatial dims don't shrink below 1×1
    after stride-2 downsampling (i.e. max layers = floor(log2(min(h, w)))).
    """
    max_layers = int(min(data_dims[0], data_dims[1])).bit_length() - 1
    n = max(1, min(layer_count, max_layers))
    return tuple(base_filters * (2**i) for i in range(n))


def _compute_latent_dims(
    data_dims: Tuple[int, ...], n_conv_layers: int, last_filters: int
) -> int:
    """Compute the flattened size after stride-2 downsampling through conv layers."""
    h, w = data_dims[0], data_dims[1]
    for _ in range(n_conv_layers):
        h, w = ceil(h / 2), ceil(w / 2)
    return h * w * last_filters


def build_vqvae(
    data_dims: Tuple[int, ...],
    codebook_size: int,
    layer_count: int,
    dropout_rate: float = 0.01,
    buffer_capacity: int = 10_000,
    use_cdf_layer: bool = True,
) -> keras.Model:
    """
    Build a CNN-based VQ-VAE model for 2D inputs (e.g. CDF images).

    Uses Conv2D encoder with stride-2 downsampling and Conv2DTranspose
    decoder with stride-2 upsampling. The latent/embedding dimension is
    determined by the spatial compression from ``layer_count`` stride-2
    convolutions.

    Args:
        data_dims: 2D input shape, e.g. ``(num_timeslices, num_bins)``.
        codebook_size: Number of codebook entries.
        layer_count: Number of conv layers in encoder/decoder.
        dropout_rate: Dropout rate for regularization.
        buffer_capacity: Embedding buffer capacity for codebook reestimation.
        use_cdf_layer: Apply a CDF monotonicity layer after the decoder.

    Returns:
        Keras Model with outputs:
        ``(reconstruction, commitment_loss, codebook_loss, encoding_indices)``.
    """
    hidden_dims = _cnn_hidden_dims(layer_count, data_dims)
    latent_dims = _compute_latent_dims(data_dims, len(hidden_dims), hidden_dims[-1])
    inputs = keras.Input(shape=data_dims, name="inputs")

    # ── Encoder ──────────────────────────────────────────────────────────
    encoder = EncoderCNN(
        dropout_rate=dropout_rate,
        latent_dims=latent_dims,
        hidden_dims=hidden_dims,
        name="encoder_cnn",
    )
    latent = encoder(inputs)

    # ── Quantizer ────────────────────────────────────────────────────────
    quantized, commitment_loss, codebook_loss, encoding_indices = QuantizerLayer(
        num_embeddings=codebook_size,
        embedding_dim=latent_dims,
        buffer_capacity=buffer_capacity,
        name="quantizer_layer",
    )(latent)

    commitment_loss = layers.Identity(name="commitment")(commitment_loss)
    codebook_loss = layers.Identity(name="codebook")(codebook_loss)

    # ── Decoder ──────────────────────────────────────────────────────────
    decoder = DecoderCNN(
        latent_dims=latent_dims,
        output_shape=data_dims,
        hidden_dims=tuple(reversed(hidden_dims)),
        name="decoder_cnn",
    )
    x = decoder(quantized)

    if use_cdf_layer:
        num_timeslices, num_bins = data_dims
        output_dim = reduce(mul, data_dims)
        x = layers.Reshape((output_dim,), name="flatten_for_cdf")(x)
        x = CDFLayer(
            num_timeslices=num_timeslices, num_bins=num_bins, name="cdf_layer"
        )(x)
        x = layers.Reshape(data_dims, name="reconstruction")(x)
    else:
        x = layers.Reshape(data_dims, name="reconstruction")(x)

    reconstruction = x
    encoding_indices = layers.Identity(name="codebook_indices")(encoding_indices)

    return keras.Model(
        inputs=inputs,
        outputs=[
            reconstruction,
            commitment_loss,
            codebook_loss,
            encoding_indices,
        ],
        name="vqvae_cnn",
    )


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
    "mae": keras.losses.MeanAbsoluteError(name="mae", reduction="sum_over_batch_size"),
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
        use_cdf_layer=bool(config.model.use_cdf_layer),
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
