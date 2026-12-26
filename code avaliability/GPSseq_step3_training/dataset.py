import numpy as np


def load_images(path):
    with np.load(path, allow_pickle=False) as archive:
        images = {key: archive[key] for key in archive.files}
    for key, image in images.items():
        if image.shape != (256, 256) or image.dtype != np.uint8:
            raise ValueError(f'{key}: expected 256 x 256 uint8 image')
    return images


def paired_generator(moving, fixed, occlusion=False, seed=None):
    keys = sorted(moving.keys() & fixed.keys())
    if not keys:
        raise ValueError('No paired section IDs')
    rng = np.random.default_rng(seed)
    while True:
        key = rng.choice(keys)
        m = moving[key]
        f = fixed[key]
        if occlusion:
            h, w = rng.integers(30, 151, size=2)
            y = rng.integers(0, 256-h)
            x = rng.integers(0, 256-w)
            f[y:y+h, x:x+w] = 0
        yield ((m[None, ..., None].copy(), f[None, ..., None].copy()),)
