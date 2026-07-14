import os
from typing import Iterable, Tuple

import tensorflow as tf

os.environ["KERAS_BACKEND"] = "tensorflow"
import keras


@keras.saving.register_keras_serializable()
class EncoderCNN(keras.Layer):
    def __init__(
        self,
        dropout_rate: float,
        latent_dims: int = 32,
        hidden_dims: Tuple[int, ...] = (32, 64, 128),
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.latent_dims = latent_dims
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate

    def build(self, input_shape):
        layers = []

        layers.append(keras.layers.Reshape((*input_shape[1:], 1)))

        kernel_sizes = self._get_kernel_sizes(len(self.hidden_dims))
        print(
            "[EncoderCNN] input_shape=",
            input_shape,
            "hidden_dims=",
            self.hidden_dims,
            "kernel_sizes=",
            kernel_sizes,
            "latent_dims=",
            self.latent_dims,
        )
        for i, (filters, kernel_size) in enumerate(zip(self.hidden_dims, kernel_sizes)):
            print(
                f"[EncoderCNN] conv_{i + 1}: filters={filters}, kernel_size={kernel_size}, strides=2"
            )
            layers.append(
                keras.layers.Conv2D(
                    filters=filters,
                    kernel_size=kernel_size,
                    strides=2,
                    padding="same",
                    activation="elu",
                )
            )
            layers.append(keras.layers.Dropout(self.dropout_rate))

        layers.append(keras.layers.Flatten())

        flattened_size = self._compute_flattened_size(
            input_shape[1:], len(self.hidden_dims)
        )
        print(
            "[EncoderCNN] flattened_size=",
            flattened_size,
            "spatial_shape=",
            input_shape[1:],
        )

        layers.append(keras.layers.Dense(self.latent_dims, use_bias=False))
        layers.append(keras.layers.LayerNormalization(center=False, scale=False))

        self.encoder_layers = layers
        super().build(input_shape)

    def _compute_flattened_size(
        self, spatial_shape: Tuple[int, ...], n_conv_layers: int
    ) -> int:
        h, w = spatial_shape[0], spatial_shape[1]
        for _ in range(n_conv_layers):
            h, w = (h + 1) // 2, (w + 1) // 2
        return h * w * self.hidden_dims[-1]

    def _get_dense_dims(self, input_size: int, output_size: int) -> Tuple[int, ...]:
        ratio = input_size / output_size
        if ratio <= 8:
            return ()
        intermediate = int((input_size * output_size) ** 0.5)
        return (156, 80, 40)

    def _get_kernel_sizes(self, n_layers: int) -> Tuple[int, ...]:
        if n_layers <= 0:
            return ()
        if n_layers == 1:
            return (11,)
        if n_layers == 2:
            return (11, 5)
        return (11, 5) + (3,) * (n_layers - 2)

    def call(self, inputs, training=False) -> tf.Tensor:
        x = inputs
        for layer in self.encoder_layers:
            x = layer(x, training=training)
        return x
