from pathlib import Path
import cv2
import numpy as np


def load_images(folder):
    images = {}
    for path in sorted(Path(folder).iterdir()):
        if not path.is_file() or path.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}:
            continue
        if path.stem in images:
            raise ValueError(f'Duplicate image ID: {path.stem}')
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f'Cannot read {path}')
        img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_LINEAR)
        images[path.stem] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if not images:
        raise ValueError(f'No images in {folder}')
    return images


def load_pairs(fixed_dir, moving_dir):
    fixed, moving = load_images(fixed_dir), load_images(moving_dir)
    if fixed.keys() != moving.keys():
        raise ValueError('Image IDs must match in fixed and moving directories')
    ids = list(fixed)
    return (np.stack([fixed[k] for k in ids]).astype(np.float32) / 255,
            np.stack([moving[k] for k in ids]).astype(np.float32) / 255, ids)


def train_generator(fixed, moving, batch_size=32, seed=None):
    rng = np.random.default_rng(seed)
    zero_phi = np.zeros((batch_size, 256, 256, 2), dtype=np.float32)
    while True:
        idx = rng.integers(len(fixed), size=batch_size)
        f = fixed[idx, ..., None]
        m = moving[idx, ..., None]
        yield (m, f), (f, zero_phi)
