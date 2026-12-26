import tensorflow as tf
import cv2
import numpy as np

input_img_size = (256, 256, 3)

def apply_clahe_opencv(img):

    if not isinstance(img, np.ndarray):
        img = img.numpy()

    img = img.astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    img = clahe.apply(img)

    img = np.expand_dims(img, axis=-1)
    return img

def apply_clahe(img):

    img = tf.cast(img, tf.uint8)

    enhanced_img = tf.py_function(func=apply_clahe_opencv, inp=[img], Tout=tf.uint8)
    enhanced_img = tf.ensure_shape(enhanced_img, (256, 256, 1))
    enhanced_img = tf.cast(enhanced_img, tf.float32)
    return enhanced_img

def normalize_raw_img(img):

    img = tf.image.rgb_to_grayscale(img)
    avg = tf.reduce_mean(img)

    def low_fn():

        bright = tf.clip_by_value(img + 80.0, 0.0, 255.0)
        return apply_clahe(bright)

    def high_fn():

        dark = tf.clip_by_value(img - 10.0, 0.0, 255.0)
        return apply_clahe(dark)

    def mid_fn():

        return apply_clahe(img)

    img = tf.cond(
        avg < 20.0,
        low_fn,
        lambda: tf.cond(avg > 240.0, high_fn, mid_fn)
    )

    img = img / 255.0
    img = img * 2.0 - 1.0
    return img

def preprocess_raw_image(img_path):
    img = tf.io.read_file(img_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [input_img_size[0], input_img_size[1]])
    return normalize_raw_img(img)

def normalize_img(img):

    img = tf.image.rgb_to_grayscale(img)

    img = img / 255.0
    img = img * 2.0 - 1.0
    return img

def preprocess_template_image(img_path):
    img = tf.io.read_file(img_path)
    img = tf.image.decode_jpeg(img, channels=3)
    img = tf.image.resize(img, [input_img_size[0], input_img_size[1]])
    return normalize_img(img)
