import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image

def save_exact_png(slice_image, output_path):
    image = np.asarray(slice_image, dtype=np.float32)

    min_value = np.nanmin(image)
    max_value = np.nanmax(image)

    if max_value > min_value:
        image = (image - min_value) / (max_value - min_value)
    else:
        image = np.zeros_like(image)

    image_uint16 = np.round(image * 65535).astype(np.uint16)
    Image.fromarray(image_uint16).save(output_path)

def generate_target_slice(alignment, volume):
    Ox, Oy, Oz, Ux, Uy, Uz, Vx, Vy, Vz = alignment

    bounds = volume.shape

    X_size = int(round(np.sqrt(Ux**2 + Uy**2 + Uz**2)))
    Z_size = int(round(np.sqrt(Vx**2 + Vy**2 + Vz**2)))

    if X_size <= 0 or Z_size <= 0:
        raise ValueError("Invalid slice dimensions")
    Uarange = np.linspace(0, 1, X_size, endpoint=False)
    Varange = np.linspace(0, 1, Z_size, endpoint=False)
    Ugrid, Vgrid = np.meshgrid(Uarange, Varange)

    Ugrid_x = Ugrid * Ux
    Ugrid_y = Ugrid * Uy
    Ugrid_z = Ugrid * Uz
    Vgrid_x = Vgrid * Vx
    Vgrid_y = Vgrid * Vy
    Vgrid_z = Vgrid * Vz

    X_Coords = (Ugrid_x + Vgrid_x).flatten() + Ox
    Y_Coords = (Ugrid_y + Vgrid_y).flatten() + Oy
    Z_Coords = (Ugrid_z + Vgrid_z).flatten() + Oz

    X_Coords = np.round(X_Coords).astype(int)
    Y_Coords = np.round(Y_Coords).astype(int)
    Z_Coords = np.round(Z_Coords).astype(int)

    out_of_bounds = (
        (X_Coords < 0) | (X_Coords >= bounds[0]) |
        (Y_Coords < 0) | (Y_Coords >= bounds[1]) |
        (Z_Coords < 0) | (Z_Coords >= bounds[2])
    )

    X_Coords[out_of_bounds] = 0
    Y_Coords[out_of_bounds] = 0
    Z_Coords[out_of_bounds] = 0

    regions = volume[X_Coords, Y_Coords, Z_Coords]
    regions[out_of_bounds] = 0
    regions = regions.reshape((Z_size, X_size))

    return regions

OUV = "ox oy oz ux uy uz vx vy vz".split()

def sections(csv_path):
    df = pd.read_csv(csv_path, dtype={"Filenames": str})
    if df.empty or df["Filenames"].isna().any():
        raise ValueError("Missing section names")
    df["stem"] = df["Filenames"].map(lambda x: Path(x.replace(chr(92), "/")).stem)
    if df.stem.duplicated().any() or df.stem.eq("").any():
        raise ValueError("Section stems must be unique and nonempty")
    if not np.isfinite(df[OUV].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite coordinates")
    return df

def load_volume(path):
    import nrrd
    volume, _ = nrrd.read(str(path))
    return np.transpose(volume, (2, 0, 1))[:, ::-1, ::-1]

def process_csv_and_generate_slices(csv_path, volume_path, output_dir):
    df = sections(csv_path)
    volume = load_volume(volume_path)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    for _, row in df.iterrows():
        image = generate_target_slice(row[OUV].to_numpy(dtype=float), volume)
        save_exact_png(image, output / (row.stem + ".png"))

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("volume")
    p.add_argument("output")
    a = p.parse_args()
    process_csv_and_generate_slices(a.csv, a.volume, a.output)
