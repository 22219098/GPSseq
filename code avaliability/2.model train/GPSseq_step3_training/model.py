import tensorflow as tf
import voxelmorph as vxm
from losses import AddCombinedLoss


def foreground_model():
    image = tf.keras.Input(shape=(256, 256, 1), dtype=tf.float32)
    mask = tf.keras.layers.Lambda(lambda x: tf.where(x > 15, 1.0, 0.0))(image)
    return tf.keras.Model(image, [image, mask])


def build_model():
    moving = foreground_model()
    fixed = foreground_model()
    affine = vxm.networks.VxmAffineFeatureDetector((256, 256))
    _, m = moving.outputs
    _, f = fixed.outputs
    transform = affine((m, f))
    warped = vxm.layers.SpatialTransformer(fill_value=0)((m, transform))
    outputs = AddCombinedLoss()((warped, f))
    model = tf.keras.Model((*moving.inputs, *fixed.inputs), outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4))
    return model, affine
