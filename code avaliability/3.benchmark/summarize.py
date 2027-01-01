import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, linregress


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tables", nargs="+")
    p.add_argument("--output", required=True)
    p.add_argument("--bregma", help="Manual sections only. CSV columns: image_id,bregma and optional condition")
    p.add_argument(
        "--min-pred-area",
        type=float,
        default=0.0,
        help="Optional minimum predicted_area_fraction threshold (strictly > when > 0, e.g., 1e-5 to drop absent/near-zero masks)",
    )
    a = p.parse_args()
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    types = {"image_id": str, "roi": str, "Filename": str}
    d = pd.concat(
        [pd.read_csv(f, dtype=types, keep_default_na=False, float_precision="round_trip") for f in a.tables],
        ignore_index=True,
    )
    if d.duplicated(["condition", "method", "Filename"]).any():
        raise ValueError("Duplicate evaluation rows")
    for column in ["dice", "ground_truth_area_fraction"]:
        d[column] = pd.to_numeric(d[column], errors="raise")
        if not d[column].between(0, 1).all():
            raise ValueError(f"Invalid {column}")

    if a.min_pred_area > 0:
        if "predicted_area_fraction" not in d.columns:
            raise ValueError("Missing predicted_area_fraction column for --min-pred-area filtering")
        pred_area = pd.to_numeric(d["predicted_area_fraction"], errors="raise")
        before_n = len(d)
        d = d[pred_area > a.min_pred_area].copy()
        (out / "filtered_count.txt").write_text(
            f"Before: {before_n}, After (--min-pred-area {a.min_pred_area}): {len(d)}\n",
            encoding="utf-8",
        )

    d.groupby(["condition", "method", "roi"]).dice.agg(["count", "mean", "median", "std"]).to_csv(out / "roi_summary.csv")
    d.groupby(["condition", "method"]).dice.agg(["count", "mean", "median", "std"]).to_csv(out / "pooled_summary.csv")

    if a.bregma:
        b = pd.read_csv(a.bregma, dtype={"image_id": str}, keep_default_na=False)
        b["bregma"] = pd.to_numeric(b["bregma"])
        keys = ["condition", "image_id"] if "condition" in b else ["image_id"]
        x = d[d.condition.str.lower().isin(["ish", "fluo"])].merge(b, on=keys, how="left", validate="many_to_one")
        if x.empty or not np.isfinite(x.bregma).all():
            raise ValueError("No manual sections or missing bregma")
        x.groupby(["condition", "method", "bregma"]).dice.agg(["count", "mean"]).to_csv(out / "bregma_summary.csv")

    x = d[d.condition.str.lower() == "distorted"].copy()
    if x.empty:
        return
    area = x.ground_truth_area_fraction
    if (area <= 0).any():
        raise ValueError("Empty ground truth")
    labels = ["<0.5%", "0.5-1%", "1-2%", "2-5%", ">5%"]
    i = np.select([area < 0.005, area <= 0.01, area <= 0.02, area <= 0.05], [0, 1, 2, 3], default=4)
    x["area_bin"] = pd.Categorical.from_codes(i, categories=labels, ordered=True)
    x["above_070"] = x.dice > 0.70
    summary = x.groupby(["method", "area_bin"], observed=False).agg(
        n=("dice", "size"),
        mean_dice=("dice", "mean"),
        n_above_070=("above_070", "sum"),
        fraction_above_070=("above_070", "mean"),
    )
    summary["percent_above_070"] = 100 * summary.fraction_above_070
    summary.to_csv(out / "area_bins.csv")

    r = x.groupby(["method", "roi"], as_index=False).agg(
        mean_dice=("dice", "mean"),
        mean_area=("ground_truth_area_fraction", "mean"),
    )
    r["log10_area"] = np.log10(r.mean_area)
    r.to_csv(out / "region_area.csv", index=False)

    rows = []
    for method, g in r.groupby("method"):
        if len(g) < 3 or g.log10_area.nunique() < 2 or g.mean_dice.nunique() < 2:
            continue
        a1 = pearsonr(g.log10_area, g.mean_dice)
        a2 = spearmanr(g.log10_area, g.mean_dice)
        a3 = linregress(g.log10_area, g.mean_dice)
        rows.append(
            dict(
                method=method,
                n=len(g),
                pearson_r=a1.statistic,
                pearson_p=a1.pvalue,
                spearman_r=a2.statistic,
                spearman_p=a2.pvalue,
                slope=a3.slope,
                intercept=a3.intercept,
                r_squared=a3.rvalue ** 2,
            )
        )
    pd.DataFrame(rows).to_csv(out / "area_correlations.csv", index=False)


if __name__ == "__main__":
    main()
