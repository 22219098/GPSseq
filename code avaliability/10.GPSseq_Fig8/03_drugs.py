import argparse
from pathlib import Path
import pandas as pd
from settings import PAIR_CUTOFFS, FITU_LIMITS


def interactions(file):
    data = pd.read_csv(file).dropna(subset=["gene", "drug"]).copy()
    for col in ["gene", "drug"]:
        data[col] = data[col].str.strip().str.upper()
        data = data[data[col] != ""]
    status = data["regulatory approval"].fillna("").str.strip().str.lower()
    data["approved"] = status.eq("approved")
    return data.groupby(["gene", "drug"], as_index=False).approved.all()


def percentile(x):
    return (x.rank(method="average") - 1) / (len(x) - 1) if len(x) > 1 else x * 0 + 1


def fitd(genes, pairs, db):
    weights = pairs.set_index("pair_id").pair_score
    rows = []
    for drug, t in genes.merge(db, on="gene").groupby("drug"):
        t = t.sort_values(["recurrent_gene_score", "gene"], ascending=[False, True])
        hits = sorted({p for cell in t.hit_pairs for p in cell.split(";")})
        coverage = weights.loc[hits].sum() / weights.sum()
        top = t.recurrent_gene_score.head(3)
        rows.append([drug, coverage, top.sum() / 3, top.max(), len(hits), ";".join(t.gene), t.approved.all()])
    out = pd.DataFrame(rows, columns=["drug", "WeightedPairCoverage", "Top3GeneEvidence",
                                     "BestGeneScore", "PairsCovered", "TargetGenes", "approved"])
    out["FitDDrugScore"] = (percentile(out.WeightedPairCoverage) + percentile(out.Top3GeneEvidence)) / 2
    out["final_drug_rank"] = out.FitDDrugScore.rank(ascending=False, method="min").astype(int)
    return out.sort_values(["FitDDrugScore", "drug"], ascending=[False, True])


def fitu(genes, db, roi):
    rows = []
    for drug, t in genes.merge(db, on="gene").groupby("drug"):
        t = t.sort_values(["final_gene_score", "gene"], ascending=[False, True])
        rows.append([roi, drug, t.final_gene_score.head(3).sum() / 3, ";".join(t.gene), t.approved.all()])
    out = pd.DataFrame(rows, columns=["ROI", "drug", "Top3GeneEvidence", "hit_genes", "approved"])
    out["FitUDrugScore"] = out.Top3GeneEvidence.rank(method="average", pct=True)
    return out.sort_values(["FitUDrugScore", "drug"], ascending=[False, True])


def cross_roi(tables, weights, k):
    retained = [tables[roi].head(k) for roi in weights.index if not tables[roi].empty]
    if not retained:
        raise ValueError("No mapped drugs across regions")
    data = pd.concat(retained, ignore_index=True)
    data["weighted"] = data.FitUDrugScore * data.ROI.map(weights)
    out = data.groupby("drug", as_index=False).agg(
        FitUCrossROIScore=("weighted", "sum"), n_ROIs=("ROI", "nunique"),
        mean_score=("FitUDrugScore", "mean"), max_score=("FitUDrugScore", "max"),
        n_targets=("hit_genes", lambda s: len({g for cell in s for g in cell.split(";")})),
        covered_ROIs=("ROI", ";".join), approved=("approved", "all")
    )
    out = out.sort_values(["FitUCrossROIScore", "n_ROIs", "mean_score", "max_score", "drug"],
                           ascending=[False, False, False, False, True])
    out["overall_summary_rank"] = range(1, len(out) + 1)
    out["selected_top_n_per_roi"] = k
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("dgidb")
    parser.add_argument("rms")
    args = parser.parse_args()
    root = args.output
    db = interactions(args.dgidb)
    rms = pd.read_csv(args.rms).set_index("region").RMS_t
    assert len(rms) == 48 and rms.index.is_unique and rms.notna().all()
    weights = rms.rank(method="average", pct=True)
    weights /= weights.sum()
    tables = {}
    (root / "roi_drugs").mkdir(exist_ok=True)
    for roi in weights.index:
        table = fitu(pd.read_csv(root / "scored_U" / f"{roi}.csv"), db, roi)
        table.to_csv(root / "roi_drugs" / f"{roi}.csv", index=False)
        tables[roi] = table
    for label, cutoffs in PAIR_CUTOFFS.items():
        for k in cutoffs:
            genes = pd.read_csv(root / f"{label}_genes_{k}.csv")
            pairs = pd.read_csv(root / f"{label}_pairs_{k}.csv")
            ranking = fitd(genes, pairs, db)
            ranking.to_csv(root / f"{label}_drugs_{k}.csv", index=False)
    for k in FITU_LIMITS:
        ranking = cross_roi(tables, weights, k)
        ranking.to_csv(root / f"FitU_drugs_{k}.csv", index=False)


if __name__ == "__main__":
    main()
