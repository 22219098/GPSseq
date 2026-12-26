import argparse
from pathlib import Path
import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
out = parser.parse_args().output
config = Path(__file__).parent / "config"
regions = pd.read_csv(out / "top5.csv").region.tolist()
mapping = pd.read_csv(config / "module_mapping.csv")
modules = mapping.Manual_GO_term.unique()
excluded = pd.read_csv(config / "parent_exclusions.csv").parentTerm
overrides = pd.read_csv(config / "parent_overrides.csv").set_index("original").replacement
reduced = pd.read_csv(out / "reduced.csv")[["go", "parentTerm"]]
reduced["parentTerm"] = reduced.parentTerm.str.strip()
reduced = reduced[~reduced.parentTerm.isin(excluded)].copy()
reduced["parentTerm"] = reduced.parentTerm.replace(overrides.to_dict())
reduced = reduced.merge(mapping, on="parentTerm", validate="many_to_one")
terms = pd.read_csv(out / "terms.csv")
terms = terms.merge(reduced, left_on="Term", right_on="go", validate="many_to_one")
terms = terms.rename(columns={"brain_region": "ROI", "regulation": "Direction"})
keys = ["ROI", "Manual_GO_term", "parentTerm"]
parents = terms.sort_values(["LogP", "Term"]).drop_duplicates(keys + ["Direction"]).copy()
counts = parents.InTerm_InList.str.split("/", expand=True).astype(float)
parents["GeneRatio"] = counts[0] / counts[1]
assert parents.GeneRatio.between(0, 1, inclusive="right").all()
parents["NegLogP"] = -parents.LogP
parents["ParentTermScore"] = parents.GeneRatio * np.log1p(parents.NegLogP)
parents[keys + ["Direction", "Term", "GeneRatio", "NegLogP", "ParentTermScore"]].to_csv(
    out / "parent_terms.csv", index=False
)
best = parents.sort_values("ParentTermScore", ascending=False, kind="stable").drop_duplicates(keys)
denominator = parents.groupby("Manual_GO_term").parentTerm.nunique()
scores = best.groupby(keys[:2]).ParentTermScore.sum().unstack(fill_value=0)
scores = scores.div(denominator, axis=1).reindex(index=regions, columns=modules, fill_value=0)
scores.to_csv(out / "module_scores.csv")
rows = []
for roi in regions:
    top = scores.loc[roi].nlargest(3)
    if (top <= 0).any() or len(top) != 3:
        raise ValueError(f"Fewer than three positive modules for {roi}")
    for rank, (module, value) in enumerate(top.items(), 1):
        rows.append([roi, module, rank, value, value / top.sum()])
pd.DataFrame(rows, columns=["ROI", "Module", "Rank", "ModuleScore", "Share"]).to_csv(
    out / "top3_modules.csv", index=False
)
