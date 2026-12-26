import argparse
from pathlib import Path
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("regional", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
regions = pd.read_csv(args.output / "top5.csv").region.tolist()
assert len(regions) == len(set(regions)) == 5
out = args.output / "genes"
out.mkdir(exist_ok=True)
sets = {}
for roi in regions:
    def candidates(kind):
        path = args.regional / f"{kind}_candidates" / f"{kind}_{roi}_all_genes.csv"
        data = pd.read_csv(path)
        assert data.gene.notna().all() and data.gene.is_unique
        return data

    d, u = candidates("FitD"), candidates("FitU")
    genes = u[u.gene.isin(d.gene)]
    sets[roi] = set(genes.gene)
    for direction, mask in [("up", genes.logFC > 0), ("down", genes.logFC < 0)]:
        genes.loc[mask, "gene"].to_csv(out / f"{roi}_{direction}.txt", index=False, header=False)

membership = pd.DataFrame({"gene": sorted(set.union(*sets.values()))})
for roi in regions:
    membership[roi] = membership.gene.isin(sets[roi]).astype(int)
membership["n_ROIs"] = membership[regions].sum(axis=1)
membership.to_csv(out / "membership.csv", index=False)
specific = membership.n_ROIs.eq(1)
counts = membership[regions].sum()
summary = pd.DataFrame({"total": counts, "specific": membership.loc[specific, regions].sum()})
summary.loc["Union"] = [len(membership), specific.sum()]
summary["shared"] = summary.total - summary.specific
summary["specific_fraction"] = summary.specific / summary.total
summary.to_csv(out / "overlap_summary.csv", index_label="ROI")
