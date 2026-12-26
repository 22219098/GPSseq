import argparse
from pathlib import Path
import shutil
import numpy as np
import pandas as pd


def assess(path):
    mask = np.load(path, allow_pickle=False)
    if mask.ndim != 2 or not np.isin(mask, [0, 1]).all():
        raise ValueError(f"Invalid binary mask: {path}")
    n = int(mask.sum())
    area = n / mask.size if mask.size else 0
    row = dict(file_name=path.name, positive_pixels=n, area_ratio=area,
               primary_shift_median_dice=np.nan, primary_shift_min_dice=np.nan,
               include_primary_dice=False)
    if n < 5 or area < 0.00001:
        return row
    pad = np.pad(mask.astype(bool), 5)
    shifts = np.rint(2 * np.array([(np.sin(t), np.cos(t)) for t in np.arange(8)*np.pi/4])).astype(int)
    scores = [np.count_nonzero(pad & np.roll(pad, (dy, dx), axis=(0, 1))) / n
              for dy, dx in shifts]
    median, minimum = float(np.median(scores)), min(scores)
    keep = median >= 0.85 and minimum >= 0.75
    row.update(primary_shift_median_dice=median, primary_shift_min_dice=minimum,
               include_primary_dice=keep)
    return row


def area_reference(results):
    valid = results.dropna(subset=["primary_shift_median_dice"])
    if valid.empty:
        return dict(global_cutoff_found=False, global_area_ratio_cutoff=np.nan)
    by_area = valid.groupby("area_ratio")["include_primary_dice"].agg(["sum", "size"])
    cum = by_area.iloc[::-1].cumsum().iloc[::-1]
    retention = cum["size"] / len(valid)
    stable = (cum["sum"] / cum["size"])[retention >= 0.80]
    target = stable[stable >= 0.95]
    cutoff = target.index.min() if len(target) else stable.idxmax()
    return dict(global_cutoff_found=bool(len(target)), global_area_ratio_cutoff=cutoff,
                global_area_percent_cutoff=100*cutoff, retained_fraction=retention.loc[cutoff],
                stable_fraction_above_cutoff=stable.loc[cutoff])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    paths = sorted(a.source.glob("*.npy"))
    if not paths:
        raise ValueError("No input masks")
    results = pd.DataFrame(assess(path) for path in paths)
    included = a.output / "included_masks"
    a.output.mkdir(parents=True, exist_ok=False)
    included.mkdir()
    results.to_csv(a.output / "stability.csv", index=False)
    pd.DataFrame([area_reference(results)]).to_csv(a.output / "area_reference.csv", index=False)
    for name in results.loc[results.include_primary_dice, "file_name"]:
        shutil.copy2(a.source / name, included / name)


if __name__ == "__main__":
    main()
