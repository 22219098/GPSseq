import argparse
from pathlib import Path
import pandas as pd
from settings import FITD_REFERENCE, FITU_REFERENCE
from rankings import read_ranking

aliases = {"DAUNORUBICIN HYDROCHLORIDE": "DAUNORUBICIN LIPOSOMAL"}
bbb_column = "Predicted BBB permeability"


def candidates(root, network, threshold, rank_column):
    ranking = read_ranking(root, network, threshold)
    top = ranking.head(len(ranking) * 5 // 100)
    if "approved" in top:
        approved = top.approved.astype(str).str.lower().isin(["true", "1", "approved"])
    else:
        approved = top.approval_summary.str.strip().str.lower().eq("approved")
    keep = top.loc[approved, ["drug", "rank"]].copy()
    keep["drug"] = keep.drug.replace(aliases)
    return keep.groupby("drug")["rank"].min().rename(rank_column)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("bbb", type=Path, nargs="?")
    args = parser.parse_args()
    out = args.output
    d = candidates(out, "Positive", FITD_REFERENCE, "FitD+ rank")
    u = candidates(out, "FitU", FITU_REFERENCE, "FitU rank")
    shortlist = pd.concat([d, u], axis=1).astype("Int64").sort_index()
    shortlist.index.name = "Drug"
    shortlist["source"] = "Both"
    shortlist.loc[shortlist["FitU rank"].isna(), "source"] = "FitD+ only"
    shortlist.loc[shortlist["FitD+ rank"].isna(), "source"] = "FitU only"
    ratings = pd.read_csv(Path(__file__).parent / "config" / "drug_evaluation.csv")
    criteria = list(ratings.columns[3:-1])
    assert len(criteria) == 8 and ratings[criteria].isin([0, 0.5, 1]).all().all()
    shortlist["Included in Fig. 8c"] = shortlist.index.isin(ratings.Compound)
    shortlist.to_csv(out / "shortlist.csv")
    result = ratings.merge(shortlist, left_on="Compound", right_index=True, validate="one_to_one")
    missing = ratings.loc[~ratings.Compound.isin(result.Compound), "Compound"]
    if len(missing):
        raise ValueError("Fig. 8c compounds absent from the shortlist: " + ", ".join(missing))
    if args.bbb:
        bbb = pd.read_csv(args.bbb, usecols=["Drug", "BBB"])
        bbb["Drug"] = bbb.Drug.str.upper().str.split().str.join(" ")
        result[bbb_column] = result.Compound.map(bbb.set_index("Drug").BBB)
    assert result[bbb_column].dropna().between(0, 1).all()
    result = result.rename(columns={"source": "Source"})
    columns = ["Compound", "Label", "Source", "FitD+ rank", "FitU rank", "Tier"] + criteria + [bbb_column]
    result = result[columns]
    result.to_csv(out / "Fig8c_20.csv", index=False, encoding="utf-8-sig", na_rep="N/A")
    result["BBB_class"] = result[bbb_column].ge(0.5).astype("Int64").mask(result[bbb_column].isna())
    result["meets_all_criteria"] = result[criteria].ge(0.5).all(axis=1) & result.BBB_class.eq(1)
    result.to_csv(out / "evaluation.csv", index=False)


if __name__ == "__main__":
    main()
