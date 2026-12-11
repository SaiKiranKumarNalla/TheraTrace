"""Lesion-level evaluation of model masks (as is and harmonised) against the DEEP-PSMA expert labels.

WHY: Dice is volume-weighted. A few mL of extra regions barely move it in a patient with hundreds of mL of disease, but the
same few mL can create FDG+/PSMA- disease and change eligibility. This pass lists every connected region (26-connectivity):
  - model regions with no overlap with any expert lesion  -> "extra" (false-positive lesion), with volume, SUVmax, organ
  - expert lesions with no overlap with any model region   -> "missed" (false-negative lesion), with volume, SUVmax, organ
  - everything else                                        -> "matched"
Organ = most frequent TotalSegmentator v2 label inside the region (0 = outside organ masks).
Streams PET/TTB/totseg/threshold from Zenodo and predictions from Drive into temp dirs (as discordance_local.py);
resumable append to drive_sync/eval/lesion_level.csv. Patient count is asserted at the end (ERRORS.md E19)."""
import sys as _sys  # src on the path when run from the repo root
_sys.path.insert(0, "src")
from petct.stream import pred_copy_cmd, pred_root  # local folder (PETCT_PRED_DIR) or Google Drive via rclone
import json, os, subprocess, tempfile, time
import numpy as np, pandas as pd, SimpleITK as sitk
from scipy import ndimage
from remotezip import RemoteZip
_sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # sibling pipeline scripts, also when imported
from discordance_local import zip_for, harmonise

OUT = "drive_sync/eval/lesion_level.csv"
S26 = np.ones((3, 3, 3), bool)  # 26-connectivity, same as the other lesion passes

def regions(pid, tr, src, mask, other, pet, org, vml):
    """One row per connected region of `mask`; status by any-voxel overlap with `other` (the opposite mask)."""
    lab, n = ndimage.label(mask, structure=S26)
    rows = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        m = lab[sl] == i
        hit = bool(other[sl][m].any())
        o = org[sl][m]; o = o[o > 0]
        rows.append(dict(patient=pid, tracer=tr, source=src, region=i,
                         status=("matched" if hit else ("extra" if src != "expert" else "missed")),
                         vol_ml=round(float(m.sum() * vml), 4), suvmax=round(float(pet[sl][m].max()), 3),
                         organ=int(np.bincount(o).argmax()) if o.size else 0))
    return rows

def main():
    done = set(pd.read_csv(OUT).patient) if os.path.exists(OUT) else set()
    for n in range(1, 101):
        pid = f"train_{n:04d}"
        if pid in done: continue
        t0 = time.time(); rows = []
        with tempfile.TemporaryDirectory() as tmp:
            z = RemoteZip(zip_for(n), timeout=120)
            for tr in ("PSMA", "FDG"):
                for f in ["PET.nii.gz", "TTB.nii.gz", "totseg_24.nii.gz", "threshold.json"]:
                    open(f"{tmp}/{tr}_{f}", "wb").write(z.read(f"{pid}/{tr}/{f}"))
                for k in range(4):
                    if subprocess.run([*pred_copy_cmd(), f"{pred_root()}/{pid}_{tr}.nii.gz",
                                       f"{tmp}/{tr}_pred.nii.gz"], stderr=subprocess.DEVNULL).returncode == 0: break
                    time.sleep(10)
                else: raise RuntimeError(f"rclone failed 4x for {pid} {tr}")
                pet = sitk.ReadImage(f"{tmp}/{tr}_PET.nii.gz", sitk.sitkFloat32)
                g = lambda f: sitk.Resample(sitk.ReadImage(f), pet, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
                exp_i, raw_i = sitk.Cast(g(f"{tmp}/{tr}_TTB.nii.gz") > 0, sitk.sitkUInt8), sitk.Cast(g(f"{tmp}/{tr}_pred.nii.gz") > 0, sitk.sitkUInt8)
                harm_i = harmonise(raw_i, pet, json.load(open(f"{tmp}/{tr}_threshold.json"))["suv_threshold"])
                E, R, H = (sitk.GetArrayFromImage(x) > 0 for x in (exp_i, raw_i, harm_i))
                P = sitk.GetArrayFromImage(pet); O = sitk.GetArrayFromImage(g(f"{tmp}/{tr}_totseg_24.nii.gz")).astype(np.int64)
                vml = float(np.prod(pet.GetSpacing())) / 1000
                rows += regions(pid, tr, "expert_vs_raw", E, R, P, O, vml)
                rows += regions(pid, tr, "expert_vs_harm", E, H, P, O, vml)
                rows += regions(pid, tr, "raw", R, E, P, O, vml)
                rows += regions(pid, tr, "harm", H, E, P, O, vml)
        for r in rows:  # expert regions: rename source so "missed" is relative to the right model version
            if r["source"].startswith("expert_vs_"): r["status"] = "matched" if r["status"] == "matched" else "missed"
        pd.DataFrame(rows).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
        print(pid, len(rows), "regions", f"{time.time() - t0:.0f} s", flush=True)
    d = pd.read_csv(OUT); assert d.patient.nunique() == 100, d.patient.nunique()
    print("patients:", d.patient.nunique(), "(assert 100 OK)")

if __name__ == "__main__":
    main()
