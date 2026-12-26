import tensorflow as tf
import numpy as np
from .preprocess import preprocess_raw_image, preprocess_template_image

IMG_SIZE = (256, 256)
FILL_BRIGHT = 248 / 255.0
FILL_DARK = 102 / 255.0
THRESHOLD = 140 / 255.0


def get_affine_matrix(angle_deg, tx, ty, zoom):
    angle_rad = angle_deg * np.pi / 180.0
    cos = tf.math.cos(angle_rad)
    sin = tf.math.sin(angle_rad)

    zoom = 1.0 + zoom

    transform = tf.stack([
        zoom * cos, -zoom * sin, tx,
        zoom * sin,  zoom * cos, ty,
        0.0,         0.0
    ])
    transform.set_shape([8])
    return transform

def apply_affine(img, transform, fill_value=0.0):
    transform = tf.reshape(transform, [1, 8])
    img = tf.expand_dims(img, 0)
    result = tf.raw_ops.ImageProjectiveTransformV3(
        images=img,
        transforms=transform,
        output_shape=IMG_SIZE,
        fill_value=fill_value,
        interpolation="BILINEAR"
    )
    return tf.squeeze(result, 0)


def generate_shared_occlusion_mask(max_ratio=0.5):
    h, w = IMG_SIZE
    max_area = int(h * w * max_ratio)

    max_mask_h = h - 1
    max_mask_w = w - 1

    mask_h = tf.random.uniform([], int(h * 0.1), max_mask_h, dtype=tf.int32)
    mask_w = tf.minimum(max_area // mask_h, max_mask_w)
    mask_w = tf.cast(mask_w, tf.int32)

    pad_top_limit = tf.maximum(h - mask_h, 1)
    pad_left_limit = tf.maximum(w - mask_w, 1)

    top = tf.random.uniform([], 0, pad_top_limit, dtype=tf.int32)
    left = tf.random.uniform([], 0, pad_left_limit, dtype=tf.int32)

    mask = tf.ones([mask_h, mask_w, 1], dtype=tf.float32)
    paddings = [[top, h - top - mask_h], [left, w - left - mask_w], [0, 0]]
    full_mask = tf.pad(mask, paddings, constant_values=0)
    return full_mask


def fill_background(img, mask, fill_value):
    return img * (1.0 - mask) + fill_value * mask


def enhance_pair(brain_img, template_img):
    mean_brightness = tf.reduce_mean(brain_img)

    angle = 0.0
    tx = tf.random.uniform([], -0.03, 0.03) * IMG_SIZE[1]
    ty = tf.random.uniform([], -0.03, 0.03) * IMG_SIZE[0]
    zoom = tf.random.uniform([], -0.05, 0.05)
    transform = get_affine_matrix(angle, tx, ty, zoom)

    brain_aug = apply_affine(brain_img, transform, fill_value=0.0)
    template_aug = apply_affine(template_img, transform, fill_value=0.0)

    occlusion_mask = generate_shared_occlusion_mask(max_ratio=0.20)

    brain_aug *= (1.0 - occlusion_mask)
    template_aug *= (1.0 - occlusion_mask)

    brain_mask = tf.cast(tf.equal(brain_aug, 0.0), tf.float32)
    template_mask = tf.cast(tf.equal(template_aug, 0.0), tf.float32)

    brain_fill_val = tf.cond(
        mean_brightness > THRESHOLD,
        lambda: tf.constant(FILL_BRIGHT, tf.float32),
        lambda: tf.constant(FILL_DARK, tf.float32)
    )

    brain_aug = fill_background(brain_aug, brain_mask, brain_fill_val)
    template_aug = fill_background(template_aug, template_mask, 0.0)

    brain_aug = tf.clip_by_value(brain_aug, 0.0, 1.0)
    template_aug = tf.clip_by_value(template_aug, 0.0, 1.0)

    return brain_aug, template_aug


def preprocess_pair(brain_path, template_path):

    brain_img = preprocess_raw_image(brain_path)
    template_img = preprocess_template_image(template_path)

    brain_img = (brain_img + 1.0) / 2.0
    template_img = (template_img + 1.0) / 2.0

    brain_aug, template_aug = enhance_pair(brain_img, template_img)

    brain_aug = brain_aug * 2.0 - 1.0
    template_aug = template_aug * 2.0 - 1.0

    return brain_aug, template_aug
