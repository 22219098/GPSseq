import argparse
from pathlib import Path
import numpy as np
import pandas as pd

config = Path(__file__).parent / "config"
keys = ["ROI", "Manual_GO_term", "parentTerm"]


def annotate(reduced, mapping):
    excluded = pd.read_csv(config / "parent_exclusions.csv").parentTerm
    overrides = pd.read_csv(config / "parent_overrides.csv").set_index("original").replacement
    reduced = reduced[["go", "term", "parentTerm"]].copy()
    reduced["parentTerm"] = reduced.parentTerm.str.strip()
    reduced = reduced.loc[~reduced.parentTerm.isin(excluded)].copy()
    for original, replacement in overrides.items():
        cluster = reduced.parentTerm.eq(original)
        if cluster.any() and replacement not in reduced.loc[cluster, "term"].values:
            raise ValueError(f"{replacement} is not a member of {original}")
        reduced.loc[cluster, "parentTerm"] = replacement
    missing = set(reduced.parentTerm) - set(mapping.parentTerm)
    if missing:
        raise ValueError("Unmapped parent terms: " + ", ".join(sorted(missing)))
    return reduced.merge(mapping, on="parentTerm", validate="many_to_one")


def enrichment(out, reduced):
    terms = pd.read_csv(out / "terms.csv", usecols=["brain_region", "regulation", "Term",
                                                    "LogP", "InTerm_InList"])
    terms = terms.rename(columns={"brain_region": "ROI", "regulation": "Direction"})
    terms = terms.merge(reduced, left_on="Term", right_on="go", validate="many_to_one")
    terms = terms.sort_values(["LogP", "Term"]).drop_duplicates(["ROI", "Direction", "Term"])
    counts = terms.InTerm_InList.str.split("/", expand=True).astype(float)
    terms["GeneRatio"] = counts[0] / counts[1]
    if not ((terms.GeneRatio > 0) & (terms.GeneRatio <= 1) & (terms.LogP <= 0)).all():
        raise ValueError("Invalid enrichment data")
    terms["NegLogP"] = -terms.LogP
    return terms


def module_scores(terms, regions, modules, out):
    parents = terms.drop_duplicates(keys + ["Direction"]).copy()
    parents["ParentTermScore"] = parents.GeneRatio * np.log1p(parents.NegLogP)
    parents[keys + ["Direction", "Term", "GeneRatio", "NegLogP", "ParentTermScore"]].to_csv(
        out / "parent_terms.csv", index=False
    )
    best = parents.sort_values("ParentTermScore", ascending=False, kind="mergesort").drop_duplicates(keys)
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


def display_terms(terms, regions, out):
    display = pd.read_csv(config / "fig7d_terms.csv")
    display["term_order"] = np.arange(1, len(display) + 1)
    data = display.merge(terms.drop(columns="term"), on="go", validate="one_to_many")
    data["ROI_order"] = data.ROI.map({roi: i for i, roi in enumerate(regions, 1)})
    columns = ["Manual_GO_term", "term_order", "go", "term", "ROI_order", "ROI",
               "Direction", "GeneRatio", "NegLogP"]
    data.sort_values(["term_order", "Direction", "ROI_order"])[columns].to_csv(
        out / "fig7d.csv", index=False
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--reduced", type=Path)
    args = parser.parse_args()
    out = args.output
    regions = pd.read_csv(out / "top5.csv").region.tolist()
    mapping = pd.read_csv(config / "module_mapping.csv")
    reduced = annotate(pd.read_csv(args.reduced or out / "reduced.csv"), mapping)
    terms = enrichment(out, reduced)
    terms = terms[terms.ROI.isin(regions)]
    module_scores(terms, regions, mapping.Manual_GO_term.unique(), out)
    display_terms(terms, regions, out)


if __name__ == "__main__":
    main()
