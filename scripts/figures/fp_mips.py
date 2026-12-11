"""Render coronal PET MIPs with GT / false-positive / missed overlays for the worst-FP DEEP-PSMA scans.

Streams PET + TTB from Zenodo (HTTP range, remotezip) and predictions from Drive (rclone) into a temp dir that is
deleted per scan: only PNGs stay on the Mac (AGENTS.md: no raw imaging stored locally).
PET window fixed SUV 0-10, inverted grey (clinical MIP convention); overlays are MIPs of each mask.
"""
import sys as _sys  # src on the path when run from the repo root
_sys.path.insert(0, "src")
from petct.stream import pred_copy_cmd, pred_root  # local folder (PETCT_PRED_DIR) or Google Drive via rclone
import io, os, subprocess, sys, tempfile
import numpy as np, SimpleITK as sitk, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from remotezip import RemoteZip

CASES = [("train_0064","FDG"),("train_0062","FDG"),("train_0012","FDG"),("train_0044","PSMA"),("train_0021","PSMA"),("train_0009","PSMA")]
OUT = "docs/figures/fp_examples"
def zip_for(pid):
    n = int(pid.split("_")[1]); lo = (n - 1) // 20 * 20 + 1
    return f"https://zenodo.org/api/records/15281784/files/{lo:04d}-{lo+19:04d}.zip/content"

for pid, tr in CASES:
    with tempfile.TemporaryDirectory() as tmp:
        with RemoteZip(zip_for(pid), timeout=120) as z:
            for f in ["PET.nii.gz", "TTB.nii.gz"]:
                open(f"{tmp}/{f}", "wb").write(z.read(f"{pid}/{tr}/{f}"))
        subprocess.run([*pred_copy_cmd(), f"{pred_root()}/{pid}_{tr}.nii.gz", f"{tmp}/pred.nii.gz"], check=True, stderr=subprocess.DEVNULL)
        pet_img = sitk.ReadImage(f"{tmp}/PET.nii.gz")
        rd = lambda f: sitk.GetArrayFromImage(sitk.Resample(sitk.ReadImage(f), pet_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0)) > 0
        pet = sitk.GetArrayFromImage(pet_img); gt = rd(f"{tmp}/TTB.nii.gz"); pr = rd(f"{tmp}/pred.nii.gz")
        sz, sy, sx = pet_img.GetSpacing()[::-1]
    fp, fn, tp = pr & ~gt, gt & ~pr, pr & gt
    fig, ax = plt.subplots(1, 2, figsize=(9, 8))
    for a, axis, asp, title in [(ax[0], 1, sz / sx, "coronal"), (ax[1], 2, sz / sy, "sagittal")]:
        a.imshow(np.clip(pet.max(axis), 0, 10)[::-1], cmap="gray_r", vmin=0, vmax=10, aspect=asp)
        for m, col in [(tp, "#1a9850"), (fn, "#fdae61"), (fp, "#d73027")]:
            mm = m.max(axis)[::-1].astype(float); a.imshow(np.ma.masked_where(mm == 0, mm), cmap=matplotlib.colors.ListedColormap([col]), alpha=0.6, aspect=asp)
        a.set_title(title); a.axis("off")
    v = np.prod(pet_img.GetSpacing()) / 1000
    fig.suptitle(f"{pid} {tr}  |  green = correct, red = false positive ({fp.sum()*v:.0f} mL), orange = missed ({fn.sum()*v:.0f} mL)\nPET MIP SUV 0-10", fontsize=10)
    fig.savefig(f"{OUT}/{pid}_{tr}.png", dpi=110, bbox_inches="tight"); plt.close(fig); print("saved", pid, tr, flush=True)
