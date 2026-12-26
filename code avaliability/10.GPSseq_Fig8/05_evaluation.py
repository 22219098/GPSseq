import argparse
from pathlib import Path
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("bbb")
args = parser.parse_args()
out = args.output
sources = []
for network, label in [("Positive", "FitD+ only"), ("FitU", "FitU only")]:
    table = pd.read_csv(out / f"{network}_drugs_20.csv")
    top = table.head((len(table) + 19) // 20)
    keep = top.loc[top.approved.eq(True), ["drug"]].rename(columns={"drug": "Drug"})
    sources.append(keep.assign(source=label))
shortlist = pd.concat(sources).groupby("Drug", as_index=False).source.agg(
    lambda x: "Both" if len(x) == 2 else x.iloc[0]
)
shortlist.to_csv(out / "shortlist.csv", index=False)

ratings = pd.read_csv(Path(__file__).parent / "config" / "drug_evaluation.csv")
bbb = pd.read_csv(args.bbb, usecols=["Drug", "BBB"])
for frame in [bbb, ratings]:
    frame["Drug"] = frame.Drug.str.strip().str.upper()
criteria = [col for col in ratings if col.startswith(("L1_", "L2_", "L3_"))]
assert len(criteria) == 8 and ratings[criteria].isin([0, 0.5, 1]).all().all()
assert bbb.BBB.dropna().between(0, 1).all()
result = ratings.merge(shortlist, on="Drug", how="left", validate="one_to_one")
result = result.merge(bbb, on="Drug", how="left", validate="one_to_one")
result["BBB_class"] = result.BBB.ge(0.5).astype("Int64").mask(result.BBB.isna())
result.to_csv(out / "evaluation.csv", index=False)
