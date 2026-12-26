import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def masks(folder):
    result = {}
    for f in sorted(Path(folder).rglob("*.npy")):
        if f.name in result: raise ValueError(f"Duplicate mask: {f.name}")
        result[f.name] = f
    if not result: raise ValueError(f"No masks: {folder}")
    return result

def read(f):
    a = np.load(f, allow_pickle=False)
    if a.ndim != 2 or not np.isin(a,[0,1]).all(): raise ValueError(f"Expected 2D binary mask: {f}")
    return a.astype(bool)

def dice(g,p):
    if g.shape != p.shape: raise ValueError("Mask shapes differ")
    if not g.any():
        raise ValueError("Empty reference mask")
    return 2 * np.count_nonzero(g & p) / (np.count_nonzero(g) + np.count_nonzero(p))

def evaluate(gt_dirs, pred_dirs, eligible=None):
    gt = [masks(x) for x in gt_dirs]; pred = {k:masks(v) for k,v in pred_dirs.items()}
    names = set(gt[0]) if eligible is None else set(eligible)
    if eligible is None and any(set(d) != names for d in gt):
        raise ValueError("Annotator masks differ by filename")
    if not names: raise ValueError("Empty evaluation set")
    for d in gt+list(pred.values()):
        missing = names-set(d)
        if missing: raise ValueError(f"Missing {len(missing)} masks; examples: {sorted(missing)[:10]}")
    rows=[]
    for name in sorted(names):
        gs=[read(d[name]) for d in gt]
        if any(not g.any() for g in gs): raise ValueError(f"Empty reference: {name}")
        if eligible is not None and isinstance(eligible, dict):
            if not np.array_equal(read(eligible[name]), gs[0]):
                raise ValueError(f"Eligible mask does not match reference: {name}")
        roi,image=name[:-4].split("_",1)
        for method,d in pred.items():
            x=read(d[name]); scores=[dice(g,x) for g in gs]
            row=dict(Filename=name,roi=roi,image_id=image,method=method,dice=np.mean(scores),ground_truth_area_fraction=np.mean([g.mean() for g in gs]),predicted_area_fraction=x.mean())
            row.update({f"dice_annotator_{i+1}":v for i,v in enumerate(scores)})
            rows.append(row)
    return pd.DataFrame(rows)

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--gt",nargs="+",required=True); p.add_argument("--prediction",action="append",required=True,help="method=directory")
    p.add_argument("--eligible",help="Directory of included ground-truth masks")
    p.add_argument("--condition",required=True); p.add_argument("--output",required=True)
    a=p.parse_args(); methods=dict(x.split("=",1) for x in a.prediction)
    if len(methods)!=len(a.prediction): raise ValueError("Duplicate method")
    if a.condition.lower() in {"ish", "fluo"} and len(a.gt) != 2:
        p.error("Manual comparisons require two reference folders")
    if a.condition.lower() in {"normal", "distorted"} and (len(a.gt) != 1 or not a.eligible):
        p.error("Supply one synthetic reference and its --eligible QC directory")
    df=evaluate(a.gt,methods,masks(a.eligible) if a.eligible else None); df.insert(0,"condition",a.condition)
    df.to_csv(a.output,index=False,mode="x")
