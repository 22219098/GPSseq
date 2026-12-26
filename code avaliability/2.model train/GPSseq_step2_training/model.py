import tensorflow as tf


def build_model(weights='imagenet'):
    backbone = tf.keras.applications.ConvNeXtBase(
        include_top=False, weights=weights, pooling='avg',
        input_shape=(224, 224, 3))
    model = tf.keras.Sequential([
        backbone,
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.Dense(9, activation='linear'),
    ])
    model.build((None, 224, 224, 3))
    return model


def configure_trainable(model, stage, tail_layers=0):
    backbone = model.layers[0]
    if stage == 'head':
        backbone.trainable = False
    else:
        backbone.trainable = True
        for layer in backbone.layers:
            layer.trainable = isinstance(layer, tf.keras.layers.LayerNormalization)
        if stage == 'tail':
            if not 1 <= tail_layers <= len(backbone.layers):
                raise ValueError('tail_layers must be within backbone layer count')
            for layer in backbone.layers[-tail_layers:]:
                layer.trainable = True
        elif stage == 'full':
            for layer in backbone.layers:
                layer.trainable = True
        elif stage != 'norm':
            raise ValueError(f'Unknown stage: {stage}')
    for layer in model.layers[1:]:
        layer.trainable = True
