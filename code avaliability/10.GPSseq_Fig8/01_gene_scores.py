import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

N_RANDOM = 1000


def scale(x):
    if x.max() == x.min():
        return x * 0 + 0.5
    return (x - x.min()) / (x.max() - x.min())


def graph(links, proteins, anchors):
    info = pd.read_csv(proteins)
    names = info.set_index("#string_protein_id").preferred_name.str.strip().str.upper()
    ppi = pd.read_csv(links, usecols=["protein1", "protein2", "combined_score"])
    pairs = ppi.loc[ppi.combined_score >= 500, ["protein1", "protein2"]].apply(lambda x: x.map(names))
    pairs = pairs.dropna()
    pairs = pairs[pairs.protein1 != pairs.protein2]
    ids, genes = pd.factorize(pairs.to_numpy().ravel(), sort=False)
    i, j = ids.reshape(-1, 2).T
    adjacency = csr_matrix((np.ones(len(i)), (i, j)), shape=(len(genes), len(genes)))
    adjacency = adjacency.maximum(adjacency.T)
    adjacency.data[:] = 1
    targets = pd.read_csv(anchors).gene.dropna().str.strip().str.upper()
    seeds = np.flatnonzero(np.isin(genes, targets))
    if not len(seeds):
        raise ValueError("No mapped disease genes")
    _, labels = connected_components(adjacency[seeds][:, seeds], directed=False)
    module = seeds[labels == np.bincount(labels).argmax()]
    return adjacency, pd.Index(genes), module


def proximity(adjacency, index, module, candidates, draws):
    distances = []
    for gene in candidates:
        if gene not in index:
            distances.append((np.nan, np.nan))
            continue
        path = dijkstra(adjacency, indices=index.get_loc(gene), unweighted=True)
        observed = path[module].min()
        null = path[draws].min(axis=1)
        null = null[np.isfinite(null)]
        sd = null.std(ddof=1) if len(null) > 1 else np.nan
        z = (observed - null.mean()) / sd if sd > 0 and np.isfinite(observed) else np.nan
        distances.append((observed, z))
    return pd.DataFrame(distances, columns=["distance", "zscore"], index=candidates.index)


def score(frame):
    g = frame.dropna(subset=["zscore", "logFC", "P.Value"]).copy()
    g["network_score"] = scale(-g.zscore)
    significance = -np.log10(g["P.Value"].clip(lower=1e-300))
    g["expr_score"] = 0.4 * scale(g.logFC.abs()) + 0.6 * scale(significance)
    g["final_gene_score"] = (g.expr_score + g.network_score) / 2
    g["direction"] = np.where(g.logFC > 0, "up", "down")
    return g.sort_values(["final_gene_score", "gene"], ascending=[False, True])


def main():
    parser = argparse.ArgumentParser()
    for field in ["regional", "links", "proteins", "anchors", "output"]:
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    adjacency, index, module = graph(args.links, args.proteins, args.anchors)
    rng = np.random.RandomState(42)
    base = args.regional / "FitD_candidates"
    regions = sorted(p.name[5:-len("_all_genes.csv")] for p in base.glob("FitD_*_all_genes.csv"))
    if len(regions) != 48:
        raise ValueError("Expected 48 FitD candidate files")
    for kind in ("D", "U"):
        out = args.output / f"scored_{kind}"
        out.mkdir(parents=True, exist_ok=True)
        for roi in regions:
            d = pd.read_csv(base / f"FitD_{roi}_all_genes.csv", usecols=["gene", "logFC", "P.Value"])
            if kind == "U":
                u = pd.read_csv(args.regional / "FitU_candidates" / f"FitU_{roi}_all_genes.csv",
                                usecols=["gene"])
                d = d.loc[d.gene.isin(u.gene)].copy()
            d["gene"] = d.gene.str.strip().str.upper()
            assert d.gene.notna().all() and d.gene.is_unique and d["P.Value"].between(0, 1).all()
            draws = np.array([rng.choice(len(index), len(module), replace=False) for _ in range(N_RANDOM)])
            data = d.join(proximity(adjacency, index, module, d.gene, draws))
            score(data).to_csv(out / f"{roi}.csv", index=False)


if __name__ == "__main__":
    main()
