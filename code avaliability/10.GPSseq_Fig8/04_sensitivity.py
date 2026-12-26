import argparse
from pathlib import Path
import pandas as pd
from scipy.stats import spearmanr

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
out = parser.parse_args().output
rows = []
for network in ["Positive", "Negative", "FitU"]:
    for entity in (["drugs"] if network == "FitU" else ["genes", "drugs"]):
        key = entity[:-1]
        def ranking(k):
            table = pd.read_csv(out / f"{network}_{entity}_{k}.csv")
            if network == "FitU":
                table["rank"] = range(1, len(table) + 1)
            else:
                score = "recurrent_gene_score" if key == "gene" else "FitDDrugScore"
                table["rank"] = table[score].rank(ascending=False, method="average")
            return table.set_index(key)["rank"]

        ref = ranking(20)
        for k in range(10, 31, 5):
            test = ranking(k)
            common = ref.index.intersection(test.index)
            rho = spearmanr(ref.loc[common], test.loc[common]).statistic if len(common) > 1 else None
            row = dict(network=network, entity=entity, threshold=k, n_common=len(common), rho=rho)
            if key == "drug":
                for n in (10, 25, 50):
                    if len(ref) >= n:
                        row[f"top{n}"] = len(ref.index[:n].intersection(test.index[:n])) / n
            rows.append(row)
pd.DataFrame(rows).to_csv(out / "sensitivity.csv", index=False)
