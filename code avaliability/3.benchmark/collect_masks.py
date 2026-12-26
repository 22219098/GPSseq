import argparse, shutil
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument("root"); p.add_argument("output"); p.add_argument("--branch",choices=["new_mask_convnext","old_mask_deepslice"],required=True); a=p.parse_args()
out=Path(a.output); out.mkdir(parents=True,exist_ok=False)
for roi in sorted(Path(a.root).iterdir()):
    if not roi.is_dir(): continue
    if "_" in roi.name: raise ValueError("Use ROI abbreviations without underscores")
    branch=roi/a.branch
    if not branch.is_dir(): continue
    for image in sorted(branch.iterdir()):
        if not image.is_dir(): continue
        files=[f for f in image.glob("*.npy") if f.name!="total_displacement_field.npy"]
        if len(files)!=1: raise ValueError(f"Expected exactly one mask: {image}")
        dest=out/f"{roi.name}_{Path(image.name).stem}.npy"
        if dest.exists(): raise FileExistsError(dest)
        shutil.copy2(files[0],dest)
