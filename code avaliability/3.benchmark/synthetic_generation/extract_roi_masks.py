import argparse
from pathlib import Path
import numpy as np
from extract_atlas_slices import OUV, generate_target_slice, load_volume, sections


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("volume_dir", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--image-size", action="store_true", help="Resize to CSV width and height for manual benchmarks")
    a = p.parse_args()
    df = sections(a.csv)
    volumes = sorted(a.volume_dir.glob("*.nrrd"))
    if not volumes:
        raise ValueError("No ROI volumes")
    if a.image_size:
        import cv2
        sizes = df[["width", "height"]].to_numpy(dtype=float)
        if not (np.isfinite(sizes) & (sizes > 0) & (sizes == np.floor(sizes))).all():
            raise ValueError("Expected positive image dimensions")
    a.output.mkdir(parents=True, exist_ok=False)
    for path in volumes:
        if "_" in path.stem:
            raise ValueError("Use an ROI abbreviation without underscores")
        volume = load_volume(path)
        for _, row in df.iterrows():
            values = generate_target_slice(row[OUV].to_numpy(dtype=float), volume)
            mask = (values != 0).astype(np.uint8)
            if a.image_size:
                mask = cv2.resize(mask, (int(row.width), int(row.height)), interpolation=cv2.INTER_NEAREST)
            np.save(a.output / f"{path.stem}_{row.stem}.npy", mask)


if __name__ == "__main__":
    main()
