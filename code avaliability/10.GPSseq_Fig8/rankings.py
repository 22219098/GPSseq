import pandas as pd


def read_ranking(root, network, k):
    path = root / f"{network}_drugs_{k}.csv"
    fitu = network == "FitU"
    if not path.exists():
        path = root / (f"FitU_cross_ROI_summary_top{k}_all.csv" if fitu else
                       f"positive_fitd_drug_ranking_{k / 100:g}.csv")
    data = pd.read_csv(path, float_precision="round_trip")
    data["drug"] = data.drug.str.upper().str.split().str.join(" ")
    if data.empty or data.drug.isna().any() or data.drug.eq("").any() or data.drug.duplicated().any():
        raise ValueError(f"Missing or duplicate drug in {path}")
    if fitu and "selected_top_n_per_roi" in data and not data.selected_top_n_per_roi.eq(k).all():
        raise ValueError(f"Incorrect number of drugs per ROI in {path}")
    rank_col = "overall_summary_rank" if fitu else "final_drug_rank"
    if rank_col in data:
        data["rank"] = pd.to_numeric(data[rank_col])
    elif fitu:
        data["rank"] = range(1, len(data) + 1)
    else:
        data["rank"] = data.FitDDrugScore.rank(ascending=False, method="min")
    if not data["rank"].between(1, len(data)).all():
        raise ValueError(f"Invalid ranks in {path}")
    return data.sort_values(["rank", "drug"])
