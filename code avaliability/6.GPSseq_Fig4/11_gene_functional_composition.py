import argparse
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'5.GPSseq_Fig3'))
from reactome import read_enrichment, CATEGORIES


def summarize(source,out):
    d=read_enrichment(source)
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for x in d[d.status=='retained'].itertuples():
        if pd.isna(x.geneID):
            raise ValueError('Missing geneID for '+str(x.ID))
        genes=sorted({g.strip() for g in x.geneID.split('/') if g.strip()})
        if not genes or all(g.isdigit() for g in genes):
            raise ValueError('Use readable gene symbols in geneID')
        rows.extend((g,x.category) for g in genes)
    keys=pd.DataFrame(rows,columns=['Gene','category'])
    counts=keys.groupby(['Gene','category']).size().unstack(fill_value=0)
    counts=counts.reindex(columns=CATEGORIES,fill_value=0)
    counts.to_csv(out/'gene_counts.csv')
    profiles=100*counts.div(counts.sum(axis=1),axis=0)
    profiles.to_csv(out/'gene_percentages.csv')
    if profiles.empty:
        print('No retained membership. Composition is undefined.')
        return
    percentages=profiles.mean(axis=0)
    percentages.rename('percent').to_csv(out/'composition.csv',index_label='category')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('enrichment',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    summarize(a.enrichment,a.output)
