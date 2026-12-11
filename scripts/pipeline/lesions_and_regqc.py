"""Second streaming pass: per-lesion PSMA table (for TheraP measurable-lesion definitions) + registration QC figures.

Per patient and label source (expert/raw/harm): every PSMA connected lesion with volume (mL), SUVmax, and the
longest in-plane axis (mm, proxy for RECIST long axis) -> drive_sync/eval/psma_lesions.csv.
Registration QC: for the 3 lowest and 3 median organ-Dice patients, coronal PSMA MIP with FDG expert TTB mapped
by rigid.tfm (inverse, as chosen for all 100) -> docs/figures/reg_qc/. Streaming + temp dirs as in discordance_local.py.
"""
import sys as _sys  # src on the path when run from the repo root
_sys.path.insert(0, "src")
from petct.stream import pred_copy_cmd, pred_root  # local folder (PETCT_PRED_DIR) or Google Drive via rclone
import json, os, subprocess, tempfile, time
import numpy as np, pandas as pd, SimpleITK as sitk, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from remotezip import RemoteZip
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from discordance_local import zip_for, harmonise  # same definitions as the main analysis

OUT = "drive_sync/eval/psma_lesions.csv"; os.makedirs("docs/figures/reg_qc", exist_ok=True)
d = pd.read_csv("drive_sync/eval/discordance.csv").sort_values("organ_dice")
qc = set(d.patient[:3]) | set(d.patient.iloc[48:51])
done = set(pd.read_csv(OUT).patient) if os.path.exists(OUT) else set()
zips = {}
for n in range(1, 101):
    pid = f"train_{n:04d}"
    qc_done = os.path.exists(f"docs/figures/reg_qc/{pid}.png")
    if pid in done and (pid not in qc or qc_done): continue
    with tempfile.TemporaryDirectory() as tmp:
        url = zip_for(n); zips = zips if url in zips else {url: RemoteZip(url, timeout=120)}; z = zips[url]
        trs = ["PSMA", "FDG"] if pid in qc else ["PSMA"]
        for tr in trs:
            for f in ["PET.nii.gz", "TTB.nii.gz", "threshold.json", "rigid.tfm"]:
                open(f"{tmp}/{tr}_{f}", "wb").write(z.read(f"{pid}/{tr}/{f}"))
        for k in range(4):
            if subprocess.run([*pred_copy_cmd(), f"{pred_root()}/{pid}_PSMA.nii.gz", f"{tmp}/pred.nii.gz"], stderr=subprocess.DEVNULL).returncode == 0: break
            time.sleep(10)
        pet = sitk.ReadImage(f"{tmp}/PSMA_PET.nii.gz", sitk.sitkFloat32)
        g = lambda f: sitk.Cast(sitk.Resample(sitk.ReadImage(f), pet, sitk.Transform(), sitk.sitkNearestNeighbor, 0) > 0, sitk.sitkUInt8)
        thr = json.load(open(f"{tmp}/PSMA_threshold.json"))["suv_threshold"]
        pred = g(f"{tmp}/pred.nii.gz"); srcs = {"expert": g(f"{tmp}/PSMA_TTB.nii.gz"), "raw": pred, "harm": harmonise(pred, pet, thr)}
        petp = sitk.GetArrayFromImage(pet); sp = pet.GetSpacing(); vml = np.prod(sp) / 1000
        if pid not in done:
            rows = []
            for src, m in srcs.items():
                lab = sitk.GetArrayFromImage(sitk.ConnectedComponent(m, True))
                for i in range(1, lab.max() + 1):
                    idx = np.argwhere(lab == i)
                    ext = (idx.max(0) - idx.min(0) + 1) * np.array(sp[::-1])  # (z,y,x) extents mm
                    rows.append(dict(patient=pid, source=src, lesion=i, vol_ml=len(idx) * vml, suvmax=float(petp[lab == i].max()),
                                     long_axis_inplane_mm=float(max(ext[1], ext[2]))))
            pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
        if pid in qc:
            fdg_pet = sitk.ReadImage(f"{tmp}/FDG_PET.nii.gz", sitk.sitkFloat32)
            fdg_ttb = sitk.Cast(sitk.Resample(sitk.ReadImage(f"{tmp}/FDG_TTB.nii.gz"), fdg_pet, sitk.Transform(), sitk.sitkNearestNeighbor, 0) > 0, sitk.sitkUInt8)
            T = sitk.ReadTransform(f"{tmp}/FDG_rigid.tfm").GetInverse()
            fdg_on_psma = sitk.GetArrayFromImage(sitk.Resample(fdg_ttb, pet, T, sitk.sitkNearestNeighbor, 0)) > 0
            fdg_pet_on_psma = sitk.GetArrayFromImage(sitk.Resample(fdg_pet, pet, T, sitk.sitkLinear, 0))
            psma_ttb = sitk.GetArrayFromImage(srcs["expert"]) > 0
            asp = sp[2] / sp[0]
            fig, ax = plt.subplots(1, 2, figsize=(9, 8))
            for a, img, title in [(ax[0], petp, "PSMA PET"), (ax[1], fdg_pet_on_psma, "FDG PET mapped to PSMA space")]:
                a.imshow(np.clip(img.max(1), 0, 10)[::-1], cmap="gray_r", vmin=0, vmax=10, aspect=asp)
                for m, col in [(psma_ttb, "#1f78b4"), (fdg_on_psma, "#e31a1c")]:
                    mm = m.max(1)[::-1].astype(float); a.contour(mm, levels=[0.5], colors=col, linewidths=0.8)
                a.set_title(title); a.axis("off")
            od = float(d.set_index("patient").organ_dice[pid])
            fig.suptitle(f"{pid} registration QC (organ Dice {od:.2f}) | blue = PSMA expert TTB, red = FDG expert TTB mapped", fontsize=10)
            fig.savefig(f"docs/figures/reg_qc/{pid}.png", dpi=100, bbox_inches="tight"); plt.close(fig)
    print(pid, "qc" if pid in qc else "", flush=True)
