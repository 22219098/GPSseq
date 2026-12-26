import argparse
import csv
from pathlib import Path
import numpy as np
import pandas as pd

ANIMALS = ['sa1','sa2','sa3','MK1','MK2','MK3']
CONFIG = Path(__file__).resolve().parent/'config'
EXPECTED = dict(Basal_ganglia=10, Hippo=10, mPFC=11, limbic_system=6,
                basal_forebrain=4, midbrain=3, thalamus=5, excluded=1)


def read_counts(f):
    with f.open(encoding='utf-8-sig',newline='') as stream:
        header = next(csv.reader(stream))
    if sorted(header[1:]) != sorted(ANIMALS):
        raise ValueError(f'Check the six animal identifiers in {f}')
    x = pd.read_csv(f, index_col=0, keep_default_na=False)[ANIMALS].apply(pd.to_numeric)
    x.index = x.index.astype(str)
    if x.empty or x.index.has_duplicates or (x.index.str.strip()=='').any():
        raise ValueError(f'Invalid gene identifiers in {f}')
    if not np.isfinite(x.values).all() or (x.values<0).any() or (x.values%1!=0).any():
        raise ValueError(f'Expected nonnegative integer counts in {f}')
    return x.astype('int64')


def aggregate(source, output, subregions=None):
    cfg = pd.read_csv(CONFIG/'roi_list.csv')
    if cfg.roi.duplicated().any() or cfg.group.value_counts().to_dict()!=EXPECTED or (
            set(cfg.loc[cfg.group=='excluded','roi'])!={'RSD'}):
        raise ValueError('Invalid group manifest')
    mapping = cfg[cfg.group!='excluded']
    if subregions:
        sub = pd.read_csv(subregions, dtype=str)
        if sub.empty or sub.roi.duplicated().any() or sub.isna().any().any() or not set(sub.roi)<=set(mapping.roi):
            raise ValueError('Invalid subregion membership')
        if not sub.subregion.str.fullmatch('[A-Za-z0-9_-]+').all():
            raise ValueError('Invalid subregion name')
        joined = sub.merge(mapping,on='roi')
        if (joined.groupby('subregion').group.nunique()!=1).any():
            raise ValueError('Subregion spans different anatomical groups')
        mapping = sub.rename(columns={'subregion':'group'})
    output.mkdir(parents=True,exist_ok=False)
    for name, block in mapping.groupby('group'):
        total = None
        for roi in block.roi:
            x = read_counts(source/(roi+'.csv'))
            if x.index.str.match('(?i)^mt-').any():
                raise ValueError('Use the output from 01_mt_filter.R')
            if total is None:
                total = x
            else:
                if set(total.index)!=set(x.index):
                    raise ValueError(f'Gene sets differ in {name}: {roi}')
                total = total + x.loc[total.index]
        total.to_csv(output/(name+'.csv'),index_label='gene')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('counts',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--subregions',type=Path)
    args=p.parse_args()
    aggregate(args.counts,args.output,args.subregions)
