import argparse
from pathlib import Path
import pandas as pd
from scipy.stats import spearmanr
from rankings import read_ranking
from settings import FITD_REFERENCE, FITD_THRESHOLDS, FITU_REFERENCE, FITU_LIMITS


def compare(root, network, reference, settings):
    def ranks(k):
        return read_ranking(root, network, k).set_index("drug")["rank"]

    ref = ranks(reference)
    for k in settings:
        current = ref if k == reference else ranks(k)
        common = ref.index.intersection(current.index)
        a, b = ref.loc[common], current.loc[common]
        rho = spearmanr(a, b)[0] if min(a.nunique(), b.nunique()) > 1 else None
        row = dict(network=network, entity="drugs", threshold=k, reference=reference,
                   n_current=len(current), n_reference=len(ref), n_common=len(common), rho=rho)
        for n in (10, 25, 50):
            row[f"top{n}"] = (len(ref.index[:n].intersection(current.index[:n])) / n
                              if min(len(ref), len(current)) >= n else None)
        yield row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--network", choices=["Positive", "FitU"])
    args = parser.parse_args()
    rows = []
    for label, reference, values in [("Positive", FITD_REFERENCE, FITD_THRESHOLDS),
                                     ("FitU", FITU_REFERENCE, FITU_LIMITS)]:
        if args.network is None or args.network == label:
            rows.extend(compare(args.output, label, reference, values))
    filename = f"{args.network}_sensitivity.csv" if args.network else "sensitivity.csv"
    pd.DataFrame(rows).to_csv(args.output / filename, index=False)


if __name__ == "__main__":
    main()
