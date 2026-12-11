"""Render 2D projections for the graphical abstract (one patient). Raw volumes stream to a temp dir and are deleted;
only 2D arrays (MIPs, one CT slice, mask projections) are saved to the scratchpad given as argv[2]."""
import sys as _sys  # src on the path when run from the repo root
_sys.path.insert(0, "src")
from petct.stream import pred_copy_cmd, pred_root  # local folder (PETCT_PRED_DIR) or Google Drive via rclone
import json, subprocess, sys, tempfile
import numpy as np, SimpleITK as sitk
from remotezip import RemoteZip
sys.path.insert(0, "scripts/pipeline"); from discordance_local import zip_for, harmonise, dilate
pid, out = sys.argv[1], sys.argv[2]; n = int(pid.split("_")[1])
with tempfile.TemporaryDirectory() as tmp, RemoteZip(zip_for(n), timeout=120) as z:
    for tr in ["PSMA", "FDG"]:
        for f in ["PET.nii.gz", "CT.nii.gz", "TTB.nii.gz", "threshold.json", "rigid.tfm"]:
            open(f"{tmp}/{tr}_{f}", "wb").write(z.read(f"{pid}/{tr}/{f}"))
        subprocess.run([*pred_copy_cmd(), f"{pred_root()}/{pid}_{tr}.nii.gz", f"{tmp}/{tr}_pred.nii.gz"], check=True, stderr=subprocess.DEVNULL)
    P = sitk.ReadImage(f"{tmp}/PSMA_PET.nii.gz", sitk.sitkFloat32); F = sitk.ReadImage(f"{tmp}/FDG_PET.nii.gz", sitk.sitkFloat32)
    T = sitk.ReadTransform(f"{tmp}/FDG_rigid.tfm").GetInverse()
    R = lambda img, ref, t=sitk.Transform(), nn=True: sitk.Resample(img, ref, t, sitk.sitkNearestNeighbor if nn else sitk.sitkLinear, 0)
    m = lambda f, ref: sitk.Cast(R(sitk.ReadImage(f), ref) > 0, sitk.sitkUInt8)
    ct = sitk.GetArrayFromImage(R(sitk.ReadImage(f"{tmp}/PSMA_CT.nii.gz", sitk.sitkFloat32), P, nn=False))
    thrP = json.load(open(f"{tmp}/PSMA_threshold.json"))["suv_threshold"]; thrF = json.load(open(f"{tmp}/FDG_threshold.json"))["suv_threshold"]
    hP = harmonise(m(f"{tmp}/PSMA_pred.nii.gz", P), P, thrP); hF = harmonise(m(f"{tmp}/FDG_pred.nii.gz", F), F, thrF)
    fdg_on_p = sitk.GetArrayFromImage(R(hF, P, T)) > 0; psma_d = sitk.GetArrayFromImage(dilate(hP, 10.0)) > 0
    disc = fdg_on_p & ~psma_d
    pp = sitk.GetArrayFromImage(P); fp = sitk.GetArrayFromImage(R(F, P, T, nn=False))
    yc = int(np.argmax((pp > 0.5).sum((0, 2))))  # coronal slice through the body centre
    np.savez_compressed(out, ct=ct[:, yc, :], psma=pp.max(1), fdg=fp.max(1), seg_psma=(sitk.GetArrayFromImage(hP) > 0).max(1),
                        seg_fdg=fdg_on_p.max(1), disc=disc.max(1), asp=P.GetSpacing()[2] / P.GetSpacing()[0],
                        disc_ml=disc.sum() * np.prod(P.GetSpacing()) / 1000, suvmax=float(pp[sitk.GetArrayFromImage(hP) > 0].max()))
print("ok")
