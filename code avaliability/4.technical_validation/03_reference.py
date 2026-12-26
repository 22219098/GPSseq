import argparse
import numpy as np
import pandas as pd
import anndata as ad
from scipy import sparse

def main():
    p=argparse.ArgumentParser()
    p.add_argument('h5ad'); p.add_argument('metadata'); p.add_argument('output')
    p.add_argument('--label-column',required=True); p.add_argument('--regions',nargs='+',required=True)
    p.add_argument('--cell-column',default='cell_label'); p.add_argument('--gene-column',default='gene_symbol')
    p.add_argument('--counts',required=True,help='X, raw, or layer name; must be raw counts')
    a=p.parse_args()
    if len(a.regions)!=1: p.error('Build one reference per invocation')
    obj=ad.read_h5ad(a.h5ad)
    meta=pd.read_csv(a.metadata,dtype={a.cell_column:str}).set_index(a.cell_column)
    if not meta.index.is_unique or not obj.obs_names.is_unique: raise ValueError('Duplicate cell IDs')
    labels=meta[a.label_column].reindex(obj.obs_names)
    if a.counts=='X': X,var=obj.X,obj.var
    elif a.counts=='raw': X,var=obj.raw.X,obj.raw.var
    else: X,var=obj.layers[a.counts],obj.var
    values=X.data if sparse.issparse(X) else np.asarray(X)
    if not np.all(np.isfinite(values)&(values>=0)&(values==np.floor(values))): raise ValueError('Not raw counts')
    genes=var[a.gene_column] if a.gene_column!='index' else pd.Series(var.index,index=var.index)
    valid=genes.notna() & ~genes.astype(str).isin(['','nan','None'])
    out={}
    for region in a.regions:
        idx=np.flatnonzero(labels.eq(region).fillna(False).to_numpy())
        if not len(idx): raise ValueError(f'No cells for {region}')
        counts=np.asarray(X[idx,:].sum(axis=0,dtype=np.float64)).ravel()
        out[region]=pd.Series(counts[valid.to_numpy()],index=genes[valid].astype(str)).groupby(level=0,sort=False).sum()
    pd.DataFrame(out).to_csv(a.output,index_label='gene')
if __name__=='__main__': main()
