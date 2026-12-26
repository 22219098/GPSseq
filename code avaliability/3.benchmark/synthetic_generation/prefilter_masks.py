import argparse
from pathlib import Path
import shutil
import numpy as np

def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    files = sorted(a.source.glob("*.npy"))
    if not files:
        raise ValueError("No input masks")
    a.output.mkdir(parents=True, exist_ok=False)
    for path in files:
        arr = np.load(path, allow_pickle=False)
        if arr.ndim != 2 or not np.isin(arr, [0, 1]).all():
            raise ValueError(f"Invalid binary mask: {path}")
        if arr.size and arr.mean() >= 0.00001:
            shutil.copy2(path, a.output / path.name)

if __name__ == "__main__":
    main()
