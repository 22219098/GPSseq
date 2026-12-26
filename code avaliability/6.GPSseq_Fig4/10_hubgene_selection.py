import argparse
import math
import numpy as np
import pandas as pd

METRICS=['MCC','MNC','Closeness','Degree','Betweenness','BottleNeck']


def select(d):
    d=d[['node_name']+METRICS].copy()
    d['node_name']=d.node_name.astype('string').str.strip()
    d=d[d.node_name.notna() & d.node_name.ne('')].copy()
    if d.node_name.duplicated().any():
        raise ValueError('Duplicate node names')
    cols=[]
    for m in METRICS:
        x=pd.to_numeric(d[m],errors='coerce')
        d[m]=x=x.where(np.isfinite(x))
        n=x.count()
        if not n:
            raise ValueError('No finite values for '+m)
        rank=x.rank(ascending=False,method='average')
        cols.append(m+'_percentile')
        d[cols[-1]]=1-(rank-1)/max(n-1,1)
    d=d.dropna(subset=cols).copy()
    if d.empty:
        raise ValueError('No node has all six metrics')
    d['hub_score']=d[cols].mean(axis=1)
    d=d.sort_values(['hub_score','node_name'],ascending=[False,True])
    hub=d.head(math.ceil(len(d)/4)).copy()
    hub.insert(0,'hub_rank',range(1,len(hub)+1))
    return hub


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('input')
    p.add_argument('output')
    p.add_argument('--node-map')
    a=p.parse_args()
    hub=select(pd.read_csv(a.input,dtype={'node_name':str}))
    if a.node_map:
        m=pd.read_csv(a.node_map,dtype=str)[['name','gene name']].drop_duplicates()
        m['name']=m.name.str.strip()
        hub=hub.merge(m,left_on='node_name',right_on='name',how='left',validate='one_to_one')
        if hub['gene name'].fillna('').str.strip().eq('').any():
            raise ValueError('Missing gene symbol for a selected hub')
        hub=hub.drop(columns='name')
    hub.to_csv(a.output,index=False)
