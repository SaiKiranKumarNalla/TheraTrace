"""Tier 2 preprocessing on a cheap Colab CPU session (run via colab-main exec, Drive mounted).

Reads raw NIfTI from Drive, reorients to RAS on the NATIVE grid (no resampling: 43% of
lesions are <1 mL, see docs/DATA.md), normalises with petct.seg.preprocess_arrays, and
writes one compressed .npz per study (image fp16 [2,X,Y,Z], label uint8 [X,Y,Z], spacing)
to Drive prep/. Resumable: skips studies whose .npz already exists. Uses both CPUs.
"""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "nibabel", "monai"], check=True)  # fresh VM (E9)
import os, pathlib, time
from concurrent.futures import ProcessPoolExecutor  # 2 workers: decompression is CPU-bound
import nibabel as nib
import numpy as np
import pandas as pd

sys.path.insert(0, "/content/petct/src")
from petct.seg import preprocess_arrays  # Vibe-written, Claude-reviewed

ROOT = pathlib.Path("/content/drive/MyDrive/autopet_project")
RAW, OUT = ROOT / "raw", ROOT / "prep"
OUT.mkdir(exist_ok=True)


def one(case: str) -> str:
    """Preprocess one study; returns a short status string for the log."""
    dst = OUT / f"{case}.npz"
    if dst.exists():
        return "skip"  # resumable
    ct = nib.as_closest_canonical(nib.load(RAW / "Images-CT" / f"{case}_0000.nii.gz"))  # RAS, no resampling
    pet = nib.as_closest_canonical(nib.load(RAW / "Images-PET" / f"{case}_0001.nii.gz"))
    msk = nib.as_closest_canonical(nib.load(RAW / "Masks" / f"{case}.nii.gz"))
    assert ct.shape == pet.shape == msk.shape, f"grid mismatch {case}"  # QC guaranteed same_grid
    ct_hu = ct.get_fdata(dtype=np.float32)
    # Crop to the body (CT > -500 HU) + 10 voxel margin: removes air/couch, ~halves voxels.
    # The crop box is saved so predictions can be pasted back on the original grid for evaluation.
    nz = np.argwhere(ct_hu > -500)
    lo = np.maximum(nz.min(0) - 10, 0); hi = np.minimum(nz.max(0) + 11, ct_hu.shape)
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    img = preprocess_arrays(ct_hu[sl], pet.get_fdata(dtype=np.float32)[sl])
    lab = (msk.get_fdata(dtype=np.float32)[sl] > 0.5).astype(np.uint8)
    lost = int((msk.get_fdata(dtype=np.float32) > 0.5).sum()) - int(lab.sum())
    if lost:  # a lesion outside the body box would be a bug; log it loudly
        print(f"WARNING {case}: {lost} lesion voxels outside body crop", flush=True)
    tmp = OUT / f".{case}.tmp.npz"
    np.savez_compressed(tmp, image=img.astype(np.float16), label=lab,  # fp16 halves Drive size; [-1,1] range is safe
                        spacing=np.array(pet.header.get_zooms()[:3], np.float32),
                        crop_lo=lo, orig_shape=np.array(ct_hu.shape))
    os.replace(tmp, dst)  # atomic: no half-written file after a disconnect
    return "ok"


if __name__ == "__main__":  # run detached as a script (nohup), like phase 2a
    split = pd.read_csv(ROOT / "derived" / "split_tier2.csv")
    cases = split.case_id.tolist()
    t0 = time.time(); n = 0
    with ProcessPoolExecutor(2) as ex:
        for case, st in zip(cases, ex.map(one, cases)):
            n += 1
            if n % 50 == 0:
                print(f"{n}/{len(cases)} {st} {time.time() - t0:.0f}s", flush=True)
    print("PREP_DONE", n, round(time.time() - t0))
