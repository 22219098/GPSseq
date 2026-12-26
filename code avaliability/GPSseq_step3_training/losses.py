import tensorflow as tf


def edge_loss(y_true, y_pred):
    return tf.reduce_mean(tf.square(tf.image.sobel_edges(y_true) - tf.image.sobel_edges(y_pred)))


def combined_loss(y_true, y_pred):
    return 0.7 * tf.reduce_mean(tf.square(y_true - y_pred)) + 0.3 * edge_loss(y_true, y_pred)


class AddCombinedLoss(tf.keras.layers.Layer):
    def call(self, inputs):
        warped, fixed = inputs
        self.add_loss(combined_loss(fixed, warped))
        return inputs
