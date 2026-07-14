import keras
import tensorflow as tf


@keras.saving.register_keras_serializable()
class CDFLayer(keras.Layer):
    def __init__(self, num_timeslices: int, num_bins: int, **kwargs):
        """
        Layer that applies a CDF transformation to the input tensor.

        The transformation consists of applying a sigmoid activation,
        and cumulative summation along the bins axis to ensure the output is monotonically increasing.

        Note: The output is not necessarily a valid CDF (i.e., it may not start at 0 and end at 1).
        This is intentional to allow the model to predict values outside the [0, 1] range. This way the model
        is not forced to predict a valid cdf when the data is unusual. (Validation data may have outliers.)

        Args:
            num_timeslices (int): Number of timeslices in the data.
            num_bins (int): Number of bins in each timeslice.
        """
        super(CDFLayer, self).__init__(**kwargs)
        self.num_timeslices = num_timeslices
        self.num_bins = num_bins

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        """
        Forward pass of the CDFLayer.

        Args:
            inputs: Tensor of shape (batch_size, num_timeslices * num_bins)

        Returns:
            Tensor of shape (batch_size, num_timeslices * num_bins)
        """
        # Reshape to (batch, num_timeslices, num_bins)
        x_hat = keras.ops.reshape(
            inputs, (-1, self.num_timeslices, self.num_bins)
        )

        # sigm = keras.ops.sigmoid(x_hat)

        x_hat = keras.ops.cumsum(x_hat, axis=-1)
        # max_val = keras.ops.max(x_hat, axis=-1, keepdims=True)
        # safe_max = keras.ops.maximum(max_val, keras.backend.epsilon())
        # x_hat = keras.ops.divide(x_hat, safe_max)
        # x_hat = keras.ops.reshape(x_hat, (-1, self.num_timeslices * self.num_bins))

        return x_hat
