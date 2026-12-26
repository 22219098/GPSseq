import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from reactome import CONFIG, BACKGROUND, CATEGORIES, read_enrichment


def summarize(folder,out):
    rois=pd.read_csv(CONFIG/'roi_list.csv').roi.tolist()
    frames={}
    for f in sorted(folder.glob('*.csv')):
        roi=f.stem.split('_MK801')[0]
        if roi not in rois or roi in frames:
            raise ValueError(f'Unexpected or duplicate ROI: {roi}')
        frames[roi]=read_enrichment(f).assign(roi=roi)
    if set(rois)!=set(frames):
        raise ValueError(f'Missing ROI tables: {set(rois)-set(frames)}')
    out.mkdir(parents=True,exist_ok=False)
    d=pd.concat(frames.values(),ignore_index=True)
    d['in_oe']=(d.status=='retained') & d.category.isin(BACKGROUND.superpathway)
    keep=d[d.status=='retained'].copy()
    if (keep.pvalue==0).any():
        raise ValueError('Zero P cannot be log-transformed. Check the enrichment export.')
    best=keep.sort_values(['pvalue','ID']).drop_duplicates(['category','roi'])
    best.to_csv(out/'representatives.csv',index=False)
    m=best.pivot(index='category',columns='roi',values='pvalue')
    m=-np.log10(m.reindex(index=CATEGORIES,columns=rois).fillna(1.).astype(float))
    m.to_csv(out/'reactome_logP_matrix.csv')
    z=m.sub(m.mean(axis=1),axis=0).div(m.std(axis=1,ddof=1).replace(0,np.nan),axis=0)
    z.loc[m.nunique(axis=1)==1,:]=0.
    z.fillna(0).to_csv(out/'reactome_z.csv')
    bg=BACKGROUND.copy()
    obs=d[d.in_oe].groupby('category')
    bg['observed_count']=bg.superpathway.map(obs.size()).fillna(0).astype(int)
    bg['region_count']=bg.superpathway.map(obs.roi.nunique()).fillna(0).astype(int)
    bg['total_regions']=len(rois)
    n=bg.observed_count.sum()
    if n<=0:
        raise ValueError('O/E undefined without retained pathway occurrences')
    bg['expected_count']=n*bg.available_pathways/bg.available_pathways.sum()
    bg['OE_fold']=bg.observed_count/bg.expected_count
    bg['OE_fraction']=bg.OE_fold/bg.OE_fold.sum()
    bg.to_csv(out/'oe.csv',index=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('filtered',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    summarize(a.filtered,a.output)
