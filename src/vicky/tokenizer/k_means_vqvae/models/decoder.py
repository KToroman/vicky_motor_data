import math
import os
from typing import Iterable, Optional, Tuple

import tensorflow as tf

os.environ["KERAS_BACKEND"] = "tensorflow"
import keras

from .layers.cdf_layer import CDFLayer


@keras.saving.register_keras_serializable()
class DecoderCNN(keras.Layer):
    def __init__(
        self,
        latent_dims: int = 9,
        output_shape: Tuple[int, ...] = (64, 64),
        hidden_dims: Tuple[int, ...] = (128, 64, 32),
        dropout_rate: float = 0.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.latent_dims = latent_dims
        self._output_shape = output_shape
        self.hidden_dims = hidden_dims

    def build(self, input_shape):
        layers = []

        num_upsamples = len(self.hidden_dims)
        downsample_factor = 2**num_upsamples
        init_h = math.ceil(self._output_shape[0] / downsample_factor)
        init_w = math.ceil(self._output_shape[1] / downsample_factor)
        first_filters = self.hidden_dims[0]
        spatial_size = init_h * init_w * first_filters

        print(
            "[DecoderCNN] input_shape=",
            input_shape,
            "output_shape=",
            self._output_shape,
            "hidden_dims=",
            self.hidden_dims,
            "latent_dims=",
            self.latent_dims,
            "init_hw=",
            (init_h, init_w),
            "downsample_factor=",
            downsample_factor,
        )

        layers.append(keras.layers.Dense(spatial_size, activation="elu"))
        layers.append(keras.layers.Reshape((init_h, init_w, first_filters)))

        kernel_sizes = self._get_kernel_sizes(num_upsamples)
        print("[DecoderCNN] kernel_sizes=", kernel_sizes)

        for filters, kernel_size in zip(self.hidden_dims[1:], kernel_sizes[:-1]):
            print(
                f"[DecoderCNN] deconv: filters={filters}, kernel_size={kernel_size}, strides=2"
            )
            layers.append(
                keras.layers.Conv2DTranspose(
                    filters=filters,
                    kernel_size=kernel_size,
                    strides=2,
                    padding="same",
                    activation="elu",
                )
            )

        layers.append(
            keras.layers.Conv2DTranspose(
                filters=1,
                kernel_size=kernel_sizes[-1],
                strides=2,
                padding="same",
                activation=None,
            )
        )
        print(
            f"[DecoderCNN] deconv_out: filters=1, kernel_size={kernel_sizes[-1]}, strides=2"
        )

        produced_h = init_h * downsample_factor
        produced_w = init_w * downsample_factor
        target_h, target_w = self._output_shape

        diff_h = produced_h - target_h
        diff_w = produced_w - target_w

        if diff_h > 0 or diff_w > 0:
            crop_h = max(0, diff_h)
            crop_w = max(0, diff_w)
            print("[DecoderCNN] cropping=", (crop_h, crop_w))
            layers.append(keras.layers.Cropping2D(cropping=((0, crop_h), (0, crop_w))))

        if diff_h < 0 or diff_w < 0:
            pad_h = max(0, -diff_h)
            pad_w = max(0, -diff_w)
            print("[DecoderCNN] padding=", (pad_h, pad_w))
            layers.append(keras.layers.ZeroPadding2D(padding=((0, pad_h), (0, pad_w))))

        layers.append(
            keras.layers.Reshape((self._output_shape[0], self._output_shape[1]))
        )

        self.decoder_layers = layers
        super().build(input_shape)

    def _get_kernel_sizes(self, n_layers: int) -> Tuple[int, ...]:
        if n_layers <= 0:
            return ()
        if n_layers == 1:
            return (11,)
        if n_layers == 2:
            return (5, 11)
        return (3,) * (n_layers - 2) + (5, 11)

    def _get_dense_dims(self, input_size: int, output_size: int) -> Tuple[int, ...]:
        ratio = output_size / input_size
        if ratio <= 8:
            return ()
        intermediate = int((input_size * output_size) ** 0.5)
        return (40, 80, 156)

    def call(self, inputs, training=False) -> tf.Tensor:
        x = inputs
        for layer in self.decoder_layers:
            x = layer(x, training=training)
        return x
