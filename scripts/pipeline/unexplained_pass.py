"""Expert-free QC: uptake above the scan's SUV cut-off that the model did not outline and no normal organ explains.

The pipeline must decide on its own whether "few or no lesions" means "no disease" or "the model missed it"; the expert
outlines are used only afterwards, to score that decision. This pass computes the evidence, per patient and tracer, in
the tracer's own space (no registration):
  candidates   PET >= cut-off. PSMA SUV 3; FDG = this scan's liver-based cut-off (threshold.json: liver mean + 2 SD).
               The cut-off is computed from the patient's own liver, not from the expert outlines.
  normal       TotalSegmentator organs with physiological uptake, widened 10 mm for spill-over
               (PSMA: kidneys, bladder, liver, spleen, bowel, stomach, gallbladder; FDG: brain, heart, kidneys, bladder,
               bowel, stomach). Ureters and salivary glands have no label: components above C3 are marked head_neck
               (salivary/lacrimal region) when not in bone, and excluded from the flag volume but listed; skull lesions stay.
  model        harmonised model output widened 5 mm (main pipeline arm).
  unexplained  candidates minus normal minus model; 26-connected components >= 0.5 mL.
For evaluation only (never given to the pipeline): eval_expert_frac = share of each component inside the expert outline.
Outputs (appended per patient, resumable):
  drive_sync/eval/unexplained.csv        one row per component (U1.. by volume): organ, SUVmax, mL, centroid, head_neck
  drive_sync/eval/unexplained_scans.csv  one row per scan: cut-off, candidate / normal / model / unexplained mL
Streaming as scripts/pipeline/anatomy_pass.py (Zenodo range reads + rclone into a temp dir; nothing volumetric kept).
Usage: .venv/bin/python scripts/pipeline/unexplained_pass.py [--only train_0001]
"""
import argparse, json, os, sys, tempfile, time
import numpy as np, pandas as pd, SimpleITK as sitk
from remotezip import RemoteZip
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from anatomy_pass import NAMES, fetch  # same download path and label names as the anatomy pass
from discordance_local import dilate, harmonise, zip_for  # identical harmonisation to the main analysis
from petct.anatomy import organ_of
from petct.runlog import get_logger
from petct.config import load_config  # paths and parameters from configs/pipeline.yaml

log = get_logger("unexplained_pass")
CFG = load_config()  # published settings unless configs/pipeline.yaml is edited
OUT_C, OUT_S = f"{CFG['paths']['eval_dir']}/unexplained.csv", f"{CFG['paths']['eval_dir']}/unexplained_scans.csv"
MIN_ML = float(CFG["eligibility"]["measurable_ml"])  # 0.5 mL: smallest component reported (measurable-lesion size of the rules)
NORMAL_MM = float(CFG["qc"]["unexplained_normal_widen_mm"])  # 10.0 mm widening of normal organs (spill-over)
MODEL_MM = float(CFG["qc"]["unexplained_model_widen_mm"])  # 5.0 mm widening of the model outline (edge effects)
NORMAL = {"PSMA": ("kidney_left", "kidney_right", "kidney_cyst_left", "kidney_cyst_right", "urinary_bladder", "liver", "spleen",
                   "small_bowel", "duodenum", "colon", "stomach", "gallbladder"),
          "FDG": ("brain", "heart", "kidney_left", "kidney_right", "kidney_cyst_left", "kidney_cyst_right", "urinary_bladder",
                  "small_bowel", "duodenum", "colon", "stomach")}
IDS = {v: k for k, v in NAMES.items()}  # organ name -> label value
BONE = ("skull", "vertebrae_", "rib_", "sternum", "clavicula", "scapula", "humerus", "femur", "hip_", "sacrum", "costal")  # never excluded


def scan(tmp: str, tr: str) -> tuple[list[dict], dict]:
    """Unexplained-uptake components and scan summary for one tracer (files already in tmp)."""
    pet = sitk.ReadImage(f"{tmp}/{tr}_PET.nii.gz", sitk.sitkFloat32)
    g = lambda f: sitk.Cast(sitk.Resample(sitk.ReadImage(f"{tmp}/{tr}_{f}"), pet, sitk.Transform(), sitk.sitkNearestNeighbor, 0) > 0,
                            sitk.sitkUInt8)  # binary mask on the PET grid
    thr = json.load(open(f"{tmp}/{tr}_threshold.json"))["suv_threshold"]
    org_img = sitk.Resample(sitk.ReadImage(f"{tmp}/{tr}_totseg_24.nii.gz"), pet, sitk.Transform(), sitk.sitkNearestNeighbor, 0)
    org = sitk.GetArrayFromImage(org_img).astype(np.int64)
    p = sitk.GetArrayFromImage(pet)
    vox_ml = np.prod(pet.GetSpacing()) / 1000.0  # mm^3 -> mL
    cand = p >= thr
    normal = sitk.GetImageFromArray(np.isin(org, [IDS[n] for n in NORMAL[tr] if n in IDS]).astype(np.uint8)); normal.CopyInformation(pet)
    normal = sitk.GetArrayFromImage(dilate(normal, NORMAL_MM)) > 0
    model = harmonise(g("pred.nii.gz"), pet, thr)
    model_w = sitk.GetArrayFromImage(dilate(model, MODEL_MM)) > 0
    expert = sitk.GetArrayFromImage(g("TTB.nii.gz")) > 0  # evaluation only
    un = cand & ~normal & ~model_w
    lab = sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray(un.astype(np.uint8)), True))  # 26-connected
    c3 = np.argwhere(org == IDS["vertebrae_C3"])[:, 0] if "vertebrae_C3" in IDS else np.array([])
    head_z = c3.max() if c3.size else None  # array z index of the top of C3 (z increases upwards in these scans)
    rows = []
    if lab.max():
        sizes = np.bincount(lab.ravel())
        for k in np.argsort(-sizes):
            if k == 0 or sizes[k] * vox_ml < MIN_ML:
                continue
            m = lab == k
            z, y, x = np.argwhere(m).mean(axis=0)
            sp = pet.GetSpacing()
            organ = organ_of(m, org, NAMES)
            rows.append({"tracer": tr, "organ": organ, "suv_max": float(p[m].max()), "vol_ml": float(m.sum() * vox_ml),
                         "cx_mm": x * sp[0], "cy_mm": y * sp[1], "cz_mm": z * sp[2],
                         "head_neck": bool(head_z is not None and z > head_z and not organ.startswith(BONE)),  # salivary/lacrimal
                         "eval_expert_frac": float(expert[m].mean())})
    for i, r in enumerate(rows, 1):
        r["id"] = f"U{i}"
    body = [r for r in rows if not r["head_neck"]]
    summ = {"tracer": tr, "cutoff_suv": thr, "candidate_ml": cand.sum() * vox_ml, "normal_ml": (cand & normal).sum() * vox_ml,
            "model_ml": (sitk.GetArrayFromImage(model) > 0).sum() * vox_ml, "unexplained_ml": sum(r["vol_ml"] for r in body),
            "unexplained_n": len(body), "head_neck_ml": sum(r["vol_ml"] for r in rows if r["head_neck"]),
            "eval_expert_ml": expert.sum() * vox_ml}
    return rows, summ


def main(only=None):
    """Run for all 100 patients (or one), appending per patient so a crash loses at most one."""
    done = set(pd.read_csv(OUT_S).patient) if os.path.exists(OUT_S) and not only else set()
    zips = {}
    for n in range(1, CFG["data"]["n_patients"] + 1):  # train_0001 ... train_0100
        pid = f"train_{n:04d}"
        if pid in done or (only and pid != only):
            continue
        t0 = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            url = zip_for(n)
            zips = zips if url in zips else {url: RemoteZip(url, timeout=120)}
            try:
                fetch(zips[url], pid, tmp)
            except Exception as e:
                log.warning("skip %s: %r", pid, e); continue
            comps, scans = [], []
            for tr in ("PSMA", "FDG"):
                c, s = scan(tmp, tr)
                comps += [dict(patient=pid, **r) for r in c]; scans.append(dict(patient=pid, **s))
            if comps:
                pd.DataFrame(comps).to_csv(OUT_C, mode="a", header=not os.path.exists(OUT_C), index=False)
            pd.DataFrame(scans).to_csv(OUT_S, mode="a", header=not os.path.exists(OUT_S), index=False)
            log.info("%s unexplained PSMA %.1f mL FDG %.1f mL (%d comps) %.0f s", pid, scans[0]["unexplained_ml"],
                     scans[1]["unexplained_ml"], len(comps), time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only"); a = ap.parse_args()
    main(a.only)
