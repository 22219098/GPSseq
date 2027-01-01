import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def masks(folder):
    result = {}
    for f in sorted(Path(folder).rglob("*.npy")):
        if f.name in result:
            raise ValueError(f"Duplicate mask: {f.name}")
        result[f.name] = f
    if not result:
        raise ValueError(f"No masks: {folder}")
    return result


def read(f):
    a = np.load(f, allow_pickle=False)
    if a.ndim != 2 or not np.isin(a, [0, 1]).all():
        raise ValueError(f"Expected 2D binary mask: {f}")
    return a.astype(bool)


def dice(g, p):
    if g.shape != p.shape:
        raise ValueError("Mask shapes differ")
    if not g.any():
        raise ValueError("Empty reference mask")
    denom = np.count_nonzero(g) + np.count_nonzero(p)
    if denom == 0:
        return 0.0
    return 2 * np.count_nonzero(g & p) / denom


def evaluate(gt_dirs, pred_dirs, eligible=None):
    gt = [masks(x) for x in gt_dirs]
    pred = {k: masks(v) for k, v in pred_dirs.items()}
    if eligible is None:
        names = set().union(*(d.keys() for d in gt))
    else:
        names = set(eligible)
    if not names:
        raise ValueError("Empty evaluation set")

    for method, d in pred.items():
        missing = names - set(d)
        if missing:
            raise ValueError(f"Missing {len(missing)} masks for {method}; examples: {sorted(missing)[:10]}")

    rows = []
    for name in sorted(names):
        gt_arrays = []
        gt_areas = []
        annotator_present = []
        for d in gt:
            if name in d:
                g = read(d[name])
                if not g.any():
                    raise ValueError(f"Empty reference: {name}")
                gt_arrays.append(g)
                gt_areas.append(float(g.mean()))
                annotator_present.append(True)
            else:
                gt_arrays.append(None)
                annotator_present.append(False)

        if not gt_arrays or all(g is None for g in gt_arrays):
            raise ValueError(f"No reference mask available for: {name}")

        if eligible is not None and isinstance(eligible, dict):
            ref_g = next((g for g in gt_arrays if g is not None), None)
            if ref_g is None or not np.array_equal(read(eligible[name]), ref_g):
                raise ValueError(f"Eligible mask does not match reference: {name}")

        roi, image = name[:-4].split("_", 1)
        gt_area_mean = float(np.mean(gt_areas))

        for method, d in pred.items():
            x = read(d[name])
            scores = []
            annotator_cols = {}
            for i, (present, g) in enumerate(zip(annotator_present, gt_arrays), start=1):
                if present:
                    s = dice(g, x)
                    scores.append(s)
                    annotator_cols[f"dice_annotator_{i}"] = s
                else:
                    annotator_cols[f"dice_annotator_{i}"] = np.nan

            row = dict(
                Filename=name,
                roi=roi,
                image_id=image,
                method=method,
                dice=float(np.mean(scores)),
                ground_truth_area_fraction=gt_area_mean,
                predicted_area_fraction=float(x.mean()),
            )
            row.update(annotator_cols)
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gt", nargs="+", required=True)
    p.add_argument("--prediction", action="append", required=True, help="method=directory")
    p.add_argument("--eligible", help="Directory of included ground-truth masks")
    p.add_argument("--condition", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    methods = dict(x.split("=", 1) for x in a.prediction)
    if len(methods) != len(a.prediction):
        raise ValueError("Duplicate method")
    if a.condition.lower() in {"ish", "fluo"} and len(a.gt) != 2:
        p.error("Manual comparisons require two reference folders")
    if a.condition.lower() in {"normal", "distorted"} and (len(a.gt) != 1 or not a.eligible):
        p.error("Supply one synthetic reference and its --eligible QC directory")
    df = evaluate(a.gt, methods, masks(a.eligible) if a.eligible else None)
    df.insert(0, "condition", a.condition)
    df.to_csv(a.output, index=False, mode="x")
