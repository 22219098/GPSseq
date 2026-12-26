from pathlib import Path
from functools import lru_cache
import re
import numpy as np
import pandas as pd

CONFIG = Path(__file__).resolve().parent/'config'
EXTRA = 'Organelle biogenesis and maintenance'
BACKGROUND = pd.read_csv(CONFIG/'background_counts.csv')
CATEGORIES = BACKGROUND.superpathway.tolist()+[EXTRA]


def key(x):
    return re.sub(r'\s+', ' ', re.sub('[−–—]', '-', str(x))).strip().casefold()


@lru_cache(maxsize=1)
def hierarchy():
    h = pd.read_csv(CONFIG/'hierarchy.csv')
    paths = {}
    for col in h.columns:
        for term, root in zip(h[col], h['Level 1']):
            if pd.notna(term) and key(term):
                paths.setdefault(key(term), {}).setdefault(root.strip(),None)
    overrides = pd.read_csv(CONFIG/'manual_overrides.csv')
    manual = {key(k):v for k,v in zip(overrides.Description,overrides.level)}
    merges = pd.read_csv(CONFIG/'category_mapping.csv')
    groups = {key(k):v for k,v in zip(merges.original,merges.category)}
    drops = set(pd.read_csv(CONFIG/'excluded_levels.csv').level.map(key))
    return paths,manual,groups,drops


def classify(desc):
    paths,manual,groups,drops = hierarchy()
    k = key(desc)
    possible = paths.get(k,{})
    root = manual.get(k, next(iter(possible), ''))
    category = groups.get(key(root),root)
    if not root:
        status='unmapped'
    elif key(root) in drops:
        status='excluded'
    elif category not in CATEGORIES:
        status='outside_panel'
    else:
        status='retained'
    return root,category,status


def read_enrichment(f):
    d=pd.read_csv(f,dtype={'ID':str,'geneID':str})
    if not {'ID','Description','Count','pvalue','geneID'}<=set(d):
        raise ValueError(f'Expected readable ReactomePA table: {f}')
    for col in ['pvalue','Count']:
        d[col]=pd.to_numeric(d[col])
    if not d.pvalue.between(0,1).all() or not np.isfinite(d.Count).all() or (d.Count<0).any():
        raise ValueError(f'Invalid P or Count in {f}')
    d=d[(d.pvalue<.05)&(d.Count>=3)].copy()
    if d.ID.duplicated().any() or d[['ID','Description']].isna().any().any():
        raise ValueError(f'Check pathway IDs in {f}')
    meta=pd.DataFrame([classify(s) for s in d.Description],index=d.index,
                      columns=['root','category','status'])
    return pd.concat([d,meta],axis=1)
