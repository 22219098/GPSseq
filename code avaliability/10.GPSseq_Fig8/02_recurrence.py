import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from settings import PAIR_CUTOFFS


def percentile(x):
    return (x.rank(method="average") - 1) / (len(x) - 1) if len(x) > 1 else x * 0 + 1


def recurrence(pairs, genes, positive):
    evidence = []
    for a, b, pair_id, weight in pairs[["from", "to", "pair_id", "pair_score"]].itertuples(index=False):
        common = genes[a].merge(genes[b], on="gene", suffixes=("_a", "_b"), validate="one_to_one")
        same = common.direction_a == common.direction_b
        hits = common[same == positive]
        for hit in hits.itertuples():
            score = np.sqrt(hit.final_gene_score_a * hit.final_gene_score_b)
            evidence.append([hit.gene, pair_id, weight, score, hit.direction_a])
    data = pd.DataFrame(evidence, columns=["gene", "pair", "weight", "score", "direction"])
    total = pairs.pair_score.sum()
    assert total > 0
    rows = []
    for gene, hits in data.groupby("gene"):
        weight = hits.weight.sum()
        row = dict(gene=gene, n_pairs_hit=len(hits), hit_pairs=";".join(hits.pair),
                   weighted_frequency=weight / total, mean_pair_gene_score=hits.score.mean())
        if positive:
            up = (hits.direction == "up").sum()
            down = len(hits) - up
            dominant = "up" if up > down else "down" if down > up else "tie"
            selected = hits.direction == dominant
            share = hits.loc[selected, "weight"].sum() / weight if weight else 0
            row.update(dominant_direction=dominant, direction_consistent=selected.mean() >= 0.8 and share >= 0.8)
        rows.append(row)
    columns = ["gene", "n_pairs_hit", "hit_pairs", "weighted_frequency", "mean_pair_gene_score"]
    if positive:
        columns += ["dominant_direction", "direction_consistent"]
    out = pd.DataFrame(rows, columns=columns)
    out["recurrent_gene_score"] = (percentile(out.weighted_frequency) + percentile(out.mean_pair_gene_score)) / 2
    return out.sort_values(["recurrent_gene_score", "gene"], ascending=[False, True])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("network", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    genes = {p.stem: pd.read_csv(p) for p in (args.output / "scored_D").glob("*.csv")}
    for label, cutoffs in PAIR_CUTOFFS.items():
        pairs = pd.read_csv(args.network / f"{label}_pairs.csv")
        pairs["pair_id"] = [" -- ".join(sorted([a, b])) for a, b in zip(pairs["from"], pairs.to)]
        assert pairs.pair_id.is_unique
        pairs = pairs.sort_values("pair_score", ascending=False, kind="mergesort")
        for pct in cutoffs:
            selected = pairs.head((len(pairs) * pct + 99) // 100)
            out = recurrence(selected, genes, label == "Positive")
            selected.to_csv(args.output / f"{label}_pairs_{pct}.csv", index=False)
            out.to_csv(args.output / f"{label}_genes_{pct}.csv", index=False)


if __name__ == "__main__":
    main()
