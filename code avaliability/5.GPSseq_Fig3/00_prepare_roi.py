import argparse
from pathlib import Path
import csv
import pandas as pd
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('counts',type=Path)
p.add_argument('metadata',type=Path)
p.add_argument('excluded',type=Path)
p.add_argument('output',type=Path)
a=p.parse_args()
animals=['sa1','sa2','sa3','MK1','MK2','MK3']
expected=set(pd.read_csv(Path(__file__).parent/'config/roi_list.csv').roi)
d=pd.read_csv(a.metadata,dtype=str,keep_default_na=False)
if any(d[col].str.strip().eq('').any() for col in ['ROI','sample','animal_id','animal','group']):
    raise ValueError('Missing sample metadata')
excluded=set(pd.read_csv(a.excluded,dtype=str).ROI)
if len(excluded)!=1 or excluded & expected or set(d.ROI)!=expected|excluded:
    raise ValueError('ROI identifiers do not match the exclusion table')
if d['sample'].duplicated().any() or d.duplicated(['ROI','animal_id']).any():
    raise ValueError('Duplicate sample or ROI/animal pair')
if set(d.animal_id)!=set(animals) or not d.groupby('ROI').size().eq(6).all():
    raise ValueError('Expected six animals per ROI')
if (d.groupby('animal_id').group.nunique()!=1).any() or (d.groupby('animal_id').animal.nunique()!=1).any():
    raise ValueError('Inconsistent animal metadata')
labels=d.drop_duplicates('animal_id').set_index('animal_id').loc[animals]
if labels.duplicated(['group','animal']).any() or labels.group.nunique()!=2 or labels.group.iloc[:3].nunique()!=1 or labels.group.iloc[3:].nunique()!=1:
    raise ValueError('Check the saline and MK801 groups in animal_id order')
with a.counts.open(encoding='utf-8-sig',newline='') as stream:
    ids=next(csv.reader(stream))[1:]
if len(ids)!=len(d) or set(ids)!=set(d['sample']):
    raise ValueError('Mismatched count matrix and metadata')
x=pd.read_csv(a.counts,index_col=0,keep_default_na=False).apply(pd.to_numeric)
if x.empty or not np.isfinite(x.values).all() or (x.values<0).any() or (x.values%1!=0).any():
    raise ValueError('Expected raw counts')
if (x.index.astype(str).str.strip()=='').any():
    raise ValueError('Missing gene symbol')
x=x.groupby(level=0,sort=False).sum()
dest=a.output/'roi_counts'
dest.mkdir(parents=True,exist_ok=False)
for roi in sorted(expected):
    cols=d[d.ROI==roi].set_index('animal_id').loc[animals,'sample']
    table=x.loc[:,cols.tolist()].copy()
    table.columns=animals
    table.to_csv(dest/(roi+'.csv'),index_label='gene')
