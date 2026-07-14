import os

import numpy as np
import tensorflow as tf

os.environ["KERAS_BACKEND"] = "tensorflow"
import keras
from keras import ops


@keras.saving.register_keras_serializable()
class QuantizerLayer(keras.layers.Layer):
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        buffer_capacity: int,
        **kwargs,
    ):
        super(QuantizerLayer, self).__init__(**kwargs)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.embeddings = self.add_weight(
            name="codebook",
            shape=(self.num_embeddings, self.embedding_dim),
            initializer="random_normal",
            dtype="float32",
            trainable=True,
        )
        self.buffer_capacity = buffer_capacity
        # Embedding buffer for codebook initialization/reestimation
        self.embedding_buffer = keras.Variable(
            initializer=tf.zeros(
                (buffer_capacity, embedding_dim), dtype=tf.float32
            ),
            trainable=False,
            name="embeddings_buffer",
            shape=(buffer_capacity, embedding_dim),
        )
        self.be_active = keras.Variable(
            initializer=False, trainable=False, dtype=tf.bool, name="be_active"
        )

    def build(self, input_shape):
        super().build(input_shape)

    def set_codebook(self, centers):
        if centers.shape != (self.num_embeddings, self.embedding_dim):
            raise ValueError(
                f"Centers shape --{centers.shape}-- does not match \n codebook shape --{(self.num_embeddings, self.embedding_dim)}--"
            )

        self.embeddings.assign(centers)

    def _add_to_buffer(
        self,
        embedding_buffer,
        embeddings: tf.Tensor,
        buffer_capacity: int,
        latent_dims: int,
    ):
        """Add embeddings to circular buffer"""
        concat_buffer = keras.ops.concatenate(
            [embeddings, embedding_buffer], axis=0
        )
        embedding_buffer.assign(
            keras.ops.slice(
                concat_buffer,
                (0, 0),
                (
                    buffer_capacity,
                    latent_dims,
                ),
            )
        )

    def call(self, inputs, training=False):
        if training:
            self._add_to_buffer(
                self.embedding_buffer,
                inputs,
                self.buffer_capacity,
                self.embedding_dim,
            )

        def quantize():
            input_shape = ops.shape(inputs)
            encoding_indices, distances = self.compute_distances(inputs)
            quantized = self.get_embeddings(encoding_indices)
            quantized = ops.reshape(quantized, input_shape)
            quantized = inputs + ops.stop_gradient(quantized - inputs)
            return quantized, encoding_indices

        def skip_quantization():
            return inputs, ops.zeros((ops.shape(inputs)[0],), dtype=tf.int32)

        quantized, encoding_indices = ops.cond(
            self.be_active.value,
            quantize,
            skip_quantization,
        )
        commitment_loss = self.get_commitment_loss(inputs, quantized)
        codebook_loss = self.get_codebook_loss(inputs, quantized)

        return quantized, commitment_loss, codebook_loss, encoding_indices

    def compute_distances(self, inputs):
        # inputs shape: (batch_size, embedding_dim)
        # embeddings shape: (num_embeddings, embedding_dim)
        # We need to find the closest embedding for each input vector

        flattened = ops.reshape(inputs, newshape=[-1, self.embedding_dim])
        # flattened shape: (N, embedding_dim) where N = batch_size * spatial_dims

        # Compute L2 distances between each input and each embedding
        # Expand dims for broadcasting: flattened (N, 1, D) and embeddings (1, K, D)
        flattened_expanded = ops.expand_dims(
            flattened, axis=1
        )  # (N, 1, embedding_dim)
        embeddings_expanded = ops.expand_dims(
            self.embeddings, axis=0
        )  # (1, num_embeddings, embedding_dim)

        # Compute squared L2 distance: ||input - embedding||^2
        distances = ops.sum(
            ops.square(flattened_expanded - embeddings_expanded), axis=-1
        )  # (N, num_embeddings)

        # Get index of closest embedding (minimum distance)
        encoding_indices = ops.argmin(distances, axis=1)  # (N,)

        # Get the actual minimum distances for statistics
        min_distances = ops.min(distances, axis=1)  # (N,)

        return encoding_indices, min_distances

    def get_embeddings(self, encoding_indices):
        # encoding_indices shape: (N,) where N = batch_size * spatial_dims
        # embeddings shape: (num_embeddings, embedding_dim)
        # We need to gather the embeddings corresponding to the indices

        encodings = ops.one_hot(
            encoding_indices, self.num_embeddings
        )  # (N, num_embeddings)
        quantized = ops.matmul(
            encodings, self.embeddings
        )  # (N, embedding_dim)
        return quantized

    def get_commitment_loss(self, inputs, quantized):
        """Compute commitment loss: ||sg(z_q) - z_e||^2"""

        def calc_loss():
            loss = ops.mean(
                ops.square(ops.stop_gradient(quantized) - inputs), axis=-1
            )
            return loss

        loss = ops.cond(
            self.be_active.value,
            calc_loss,
            lambda: ops.zeros_like(inputs[:, 0]),
        )
        return loss

    def get_codebook_loss(self, inputs, quantized):
        def calc_loss():
            loss = ops.mean(
                ops.square(quantized - ops.stop_gradient(inputs)), axis=-1
            )
            return loss

        loss = ops.cond(
            self.be_active.value,
            calc_loss,
            lambda: ops.zeros_like(inputs[:, 0]),
        )
        return loss
