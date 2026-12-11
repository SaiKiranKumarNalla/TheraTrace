"""Overnight Steps 2-5 on the Colab L4 (one detached process, resumable, no supervision).

Step 2 timing on 3 scans -> Step 3 LesionTracer 5-fold inference on DEEP-PSMA (100 pts x PSMA+FDG)
-> Step 4 organ masks: DEEP-PSMA ships TotalSegmentator `totseg_24`, reused (no extra GPU)
-> Step 5 per-scan evaluation table. Writes ALL_DONE to the log; the Mac watchdog then stops the session.
Decisions (logged): mirroring TTA OFF (8x faster; noted as deviation from the challenge setting);
CT resampled onto the PET grid (DEEP-PSMA CT/PET grids differ; autoPET training had CT on the PET grid);
autoPET test split and synthetic set deferred (time/credentials).
"""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "git+https://github.com/MIC-DKFZ/autopet-3-submission.git", "SimpleITK", "pandas", "scipy"], check=True)
import json, os, pathlib, time
import numpy as np, pandas as pd, SimpleITK as sitk, torch
from scipy import ndimage

D = pathlib.Path("/content/data/deep_psma")
MODEL = next(pathlib.Path("/content/data/lesiontracer").glob("Dataset*/autoPET3_Trainer*"))
ROOT = pathlib.Path("/content/drive/MyDrive/autopet_project")
PRED = ROOT / "preds" / "deep_psma"; PRED.mkdir(parents=True, exist_ok=True)
EVAL = ROOT / "eval"; EVAL.mkdir(exist_ok=True)
TMP = pathlib.Path("/content/nn_in"); TMP.mkdir(exist_ok=True)
LOG = open("/content/overnight.log", "a")
def L(**k):
    k["t"] = time.strftime("%FT%T"); s = json.dumps(k); LOG.write(s + "\n"); LOG.flush(); print(s, flush=True)
    with open(ROOT / "logs" / "overnight.jsonl", "a") as f: f.write(s + "\n")

from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
# E15: torch>=2.6 weights_only load rejects numpy scalars stored in nnU-Net checkpoints; allowlist only numpy types (safe option)
torch.serialization.add_safe_globals([np._core.multiarray.scalar, np.dtype] + [getattr(np.dtypes, n) for n in dir(np.dtypes) if n.endswith("DType")])
pr = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False, device=torch.device("cuda"), allow_tqdm=False)
pr.initialize_from_trained_model_folder(str(MODEL), use_folds=(0, 1, 2, 3, 4), checkpoint_name="checkpoint_final.pth")
L(event="model_loaded", folds=5, model=MODEL.name)

def prep(scan):
    """Write nnU-Net inputs: _0000 = CT resampled to PET grid (HU, air pad -1024), _0001 = PET SUV."""
    pet = sitk.ReadImage(str(scan / "PET.nii.gz"), sitk.sitkFloat32)
    ct = sitk.Resample(sitk.ReadImage(str(scan / "CT.nii.gz"), sitk.sitkFloat32), pet, sitk.Transform(), sitk.sitkLinear, -1024.0)
    sitk.WriteImage(ct, str(TMP / "c_0000.nii.gz")); sitk.WriteImage(pet, str(TMP / "c_0001.nii.gz"))
    return pet

def evaluate(scan, pred, pet_img, sid, tracer):
    """Per-scan metrics vs TTB ground truth + FP voxels by totseg_24 organ label."""
    gt = sitk.GetArrayFromImage(sitk.ReadImage(str(scan / "TTB.nii.gz"))) > 0
    org = sitk.Resample(sitk.ReadImage(str(scan / "totseg_24.nii.gz")), pet_img, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    org = sitk.GetArrayFromImage(org); pet = sitk.GetArrayFromImage(pet_img)
    thr = json.load(open(scan / "threshold.json"))["suv_threshold"]
    vml = float(np.prod(pet_img.GetSpacing())) / 1000.0
    p = pred > 0; tp = (p & gt).sum(); fp = p & ~gt
    lab, n_gt = ndimage.label(gt, np.ones((3, 3, 3))); det = len(set(np.unique(lab[p])) - {0})
    plab, n_p = ndimage.label(p, np.ones((3, 3, 3))); fp_les = n_p - len(set(np.unique(plab[gt])) - {0})
    ph = p & (pet >= thr)  # prediction harmonised to the DEEP-PSMA SUV-threshold label definition
    r = dict(patient=sid, tracer=tracer, suv_threshold=thr,
             dice=2 * tp / max(p.sum() + gt.sum(), 1), dice_thr=2 * (ph & gt).sum() / max(ph.sum() + gt.sum(), 1),
             gt_ml=gt.sum() * vml, pred_ml=p.sum() * vml, fp_ml=fp.sum() * vml, fn_ml=(gt & ~p).sum() * vml,
             gt_lesions=n_gt, gt_detected=det, pred_lesions=n_p, fp_lesions=fp_les)
    ids, cnt = np.unique(org[fp], return_counts=True)
    r["fp_ml_by_organ"] = json.dumps({int(i): round(float(c * vml), 3) for i, c in zip(ids, cnt)})  # E17: fixed schema, one JSON column
    return r

while "S1_DONE" not in open("/content/s1.log").read(): time.sleep(60)  # wait for all 5 DEEP-PSMA zips
scans = sorted((p, t) for p in D.iterdir() if p.is_dir() for t in ("PSMA", "FDG") if (p / t / "PET.nii.gz").exists())
L(event="start", n_scans=len(scans))
rows_f = EVAL / "deep_psma_scan_metrics_v2.csv"  # E17: v1 had ragged organ columns
done = set(pd.read_csv(rows_f).apply(lambda r: f"{r.patient}_{r.tracer}", axis=1)) if rows_f.exists() else set()
t_all = time.time(); n = 0
for scan_dir, tracer in scans:
    sid = scan_dir.name; key = f"{sid}_{tracer}"
    if key in done: continue
    t0 = time.time(); scan = scan_dir / tracer
    try:
        pet_img = prep(scan)
        out = PRED / key
        if pathlib.Path(str(out) + ".nii.gz").exists():  # E17 rerun: reuse saved prediction, only re-evaluate
            pred = sitk.GetArrayFromImage(sitk.ReadImage(str(out) + ".nii.gz"))
        else:
            # E16: predict_from_files spawns worker processes (fails in a script without __main__ guard) -> in-process prediction
            ct_img = sitk.ReadImage(str(TMP / "c_0000.nii.gz"))
            x = np.stack([sitk.GetArrayFromImage(ct_img), sitk.GetArrayFromImage(pet_img)]).astype(np.float32)  # (2,z,y,x)
            pred = pr.predict_single_npy_array(x, {"spacing": list(pet_img.GetSpacing())[::-1]}, None, None, False)
            pred = np.asarray(pred).astype(np.uint8)
            o = sitk.GetImageFromArray(pred); o.CopyInformation(pet_img); sitk.WriteImage(o, str(out) + ".nii.gz")
        r = evaluate(scan, pred, pet_img, sid, tracer); r["seconds"] = round(time.time() - t0, 1)
        pd.DataFrame([r]).to_csv(rows_f, mode="a", header=not rows_f.exists(), index=False)
        n += 1; L(event="scan", key=key, dice=round(r["dice"], 3), sec=r["seconds"])
        if n == 3: L(event="timing", sec_per_scan=round((time.time() - t_all) / 3, 1), eta_h=round((time.time() - t_all) / 3 * (len(scans) - len(done) - 3) / 3600, 2))
    except Exception as e:  # one bad scan must not kill the night
        L(event="error", key=key, err=repr(e)[:300])
L(event="ALL_DONE", scans_done=n, hours=round((time.time() - t_all) / 3600, 2))
