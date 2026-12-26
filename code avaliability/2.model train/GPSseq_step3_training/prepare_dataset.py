import argparse
from pathlib import Path
import cv2
import numpy as np


def pack(folder, output):
    images = {}
    for path in sorted(Path(folder).iterdir()):
        if path.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif'}:
            continue
        if path.stem in images:
            raise ValueError(f'Duplicate section ID: {path.stem}')
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f'Cannot read {path}')
        images[path.stem] = cv2.resize(image, (256, 256)).astype(np.uint8)
    if not images:
        raise ValueError('No images found')
    with Path(output).open('xb') as handle:
        np.savez(handle, **images)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder')
    parser.add_argument('output')
    args = parser.parse_args()
    pack(args.folder, args.output)
