import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

COORDS = "ox oy oz ux uy uz vx vy vz".split()


def read_sections(path):
    if path.suffix.lower() != ".json":
        return pd.read_csv(path, dtype={"Filenames": str})
    rows = []
    for section in json.loads(path.read_text(encoding="utf-8-sig"))["slices"]:
        values = section["anchoring"]
        if not isinstance(values, list) or len(values) != 9:
            raise ValueError("Expected nine numeric OUV coordinates per slice")
        rows.append(dict(zip(COORDS, values), Filenames=section["filename"],
                         height=section["height"], width=section["width"]))
    return pd.DataFrame(rows)


def convert(df, scale=2.5):
    df = df.copy()
    df[COORDS] = df[COORDS].astype(float) * scale
    if df.empty or not np.isfinite(df[COORDS].to_numpy()).all():
        raise ValueError("Missing or invalid OUV values")
    return df


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--scale", type=float, choices=[1.0, 2.5], default=2.5,
                   help="2.5 for 25 to 10 micrometre voxels, 1 for unchanged units")
    a = p.parse_args()
    convert(read_sections(a.input), a.scale).to_csv(a.output, index=False, mode="x")
