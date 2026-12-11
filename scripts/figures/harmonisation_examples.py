"""Before/after harmonisation examples for the README.

For 2 PSMA and 2 FDG scans (one large and one typical Dice gain each, chosen from discordance.csv), shows the coronal PET MIP
with three outlines: expert TTB label (orange), model as is (blue) and model after harmonisation (green: 7 mm widening,
then SUV >= site threshold). Streams from Zenodo and Drive into a temp dir like discordance_local.py; nothing is kept
locally except the PNGs in docs/figures/harmonisation/.
"""
import sys as _sys  # src on the path when run from the repo root
_sys.path.insert(0, "src")
from petct.stream import pred_copy_cmd, pred_root  # local folder (PETCT_PRED_DIR) or Google Drive via rclone
import json, os, subprocess, tempfile, time
import numpy as np, pandas as pd, SimpleITK as sitk, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from remotezip import RemoteZip
_sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pipeline"))  # discordance_local lives in scripts/pipeline/
from discordance_local import zip_for, harmonise, dice

OUTDIR = "docs/figures/harmonisation"; os.makedirs(OUTDIR, exist_ok=True)
d = pd.read_csv("drive_sync/eval/discordance.csv")
picks = []
for tr in ("PSMA", "FDG"):
    g = (d[f"dice_harm_{tr}"] - d[f"dice_raw_{tr}"]).sort_values()
    picks += [(d.patient[g.index[-1]], tr, "large gain"), (d.patient[g.index[len(g) // 2]], tr, "median gain")]

def mip(a): return a.max(axis=1)[::-1]  # coronal MIP, head at top (array is z, y, x)

for pid, tr, why in picks:
    n = int(pid.split("_")[1])
    with tempfile.TemporaryDirectory() as tmp:
        z = RemoteZip(zip_for(n), timeout=120)
        for f in ["PET.nii.gz", "TTB.nii.gz", "threshold.json"]:
            open(f"{tmp}/{f}", "wb").write(z.read(f"{pid}/{tr}/{f}"))
        for k in range(4):
            if subprocess.run([*pred_copy_cmd(), f"{pred_root()}/{pid}_{tr}.nii.gz", f"{tmp}/pred.nii.gz"],
                              stderr=subprocess.DEVNULL).returncode == 0: break
            time.sleep(10)
        pet = sitk.ReadImage(f"{tmp}/PET.nii.gz", sitk.sitkFloat32)
        thr = json.load(open(f"{tmp}/threshold.json"))["suv_threshold"]
        g = lambda f: sitk.Cast(sitk.Resample(sitk.ReadImage(f), pet, sitk.Transform(), sitk.sitkNearestNeighbor, 0) > 0, sitk.sitkUInt8)
        exp, raw = g(f"{tmp}/TTB.nii.gz"), g(f"{tmp}/pred.nii.gz")
        harm = harmonise(raw, pet, thr)
        A = {k: sitk.GetArrayFromImage(v) > 0 for k, v in [("expert", exp), ("raw", raw), ("harm", harm)]}
        P = sitk.GetArrayFromImage(pet); sp = pet.GetSpacing(); asp = sp[2] / sp[0]
        vml = np.prod(sp) / 1000
    vmax = 12 if tr == "PSMA" else 8
    fig, ax = plt.subplots(1, 3, figsize=(10, 6.2), dpi=130)
    panels = [("Expert label (answer key)", "expert", "#ef6c00", None),
              ("Model as is", "raw", "#1565c0", dice(raw, exp)),
              ("Model after harmonisation", "harm", "#2e7d32", dice(harm, exp))]
    for a, (title, k, col, dsc) in zip(ax, panels):
        a.imshow(np.clip(mip(P), 0, vmax), cmap="gray_r", vmin=0, vmax=vmax, aspect=asp)
        if k != "expert":  # faint expert outline under every model panel for comparison
            a.contour(mip(A["expert"]).astype(float), levels=[0.5], colors="#ef6c00", linewidths=0.6, alpha=0.7)
        a.contour(mip(A[k]).astype(float), levels=[0.5], colors=col, linewidths=1.0)
        sub = f"{A[k].sum() * vml:.0f} mL" + (f" · Dice {dsc:.2f}" if dsc is not None else "")
        a.set_title(f"{title}\n{sub}", fontsize=10, color=col); a.axis("off")
    fig.suptitle(f"{pid} · {tr} PET · threshold SUV {thr:.1f} · {why}", fontsize=11)
    fig.text(0.5, 0.01, "orange = expert outline (also faint under the model panels) · blue = model · green = model after harmonisation",
             ha="center", fontsize=8, color="#5f6b73")
    fig.savefig(f"{OUTDIR}/{pid}_{tr}.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
    print("saved", pid, tr, why, flush=True)
