"""Training-free bone false-positive filter on the HARMONISED FDG prediction, per patient (streaming).

WHY: DEEP-PSMA FDG false positives are dominated by bone (docs/fp_by_organ.csv: 68% of FDG FP volume),
and degenerative/marrow FDG uptake is by nature low-grade (SUVmax close to background) and small.
A connected component of the harmonised FDG mask is therefore removed only if ALL of:
  (a) >= 80% of its voxels lie in totseg v2 bone labels,
  (b) its volume < 2 mL AND its SUVmax < 2 x FDG liver SUVmean (low-grade criterion), and
  (c) it does not overlap harmonised PSMA disease — disease concordant on PSMA must never be removed,
      the filter is expert-independent (no TTB is used to decide).
The PSMA side is mapped with the same rigid transform as the discordance pass (discordance_local maps
FDG into PSMA space; here the inverse maps PSMA onto the FDG grid, where PET SUV and totseg labels live).

Streaming exactly like scripts/pipeline/discordance_local.py: PET/TTB/totseg/rigid.tfm from Zenodo by HTTP range,
predictions from Drive via rclone (4 retries), temp dir per patient deleted afterwards (AGENTS.md rule 6),
resumable append to drive_sync/eval/bone_filter.csv. Recomputes discordant_ml_m5/m10/m15 with the filtered
FDG mask (PSMA side = harmonised PSMA, as in the "harm" rows of discordance.csv), plus fdg dice vs expert,
removed_ml, n_removed and removed_expert_ml (harm check, aggregated by score_bone_filter.py).

The patient count is asserted and printed at the end (ERRORS.md E19).
"""
import sys as _sys  # src on the path when run from the repo root
_sys.path.insert(0, "src")
from petct.stream import pred_copy_cmd, pred_root  # local folder (PETCT_PRED_DIR) or Google Drive via rclone
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from remotezip import RemoteZip
from scipy import ndimage as ndi  # connected components on numpy arrays

sys.path.insert(0, "src")  # petct on path when run from repo root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # sibling evaluation scripts (flip_analysis)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))  # discordance_local lives in scripts/pipeline/
from discordance_local import zip_for, harmonise, to_psma, dilate, dice  # reuse the exact streaming/mapping helpers
from flip_analysis import bone_label_ids  # bone label ids derived from the totseg json by name

OUT = "drive_sync/eval/bone_filter.csv"
LABELS_JSON = Path(__file__).resolve().parents[2] / "data_meta" / "totseg_v2_total_labels.json"
MIN_FRAC_BONE = 0.80  # share of component voxels that must lie in bone labels
MAX_VOL_ML = 2.0  # components smaller than this are "small" (mL)
SUV_FACTOR = 2.0  # components with SUVmax below SUV_FACTOR x liver SUVmean are "low-grade"


def filter_bone_components(fdg_mask, pet, bone_mask, psma_mask, voxel_ml: float, liver_suvmean: float,
                           min_frac_bone: float = MIN_FRAC_BONE, max_vol_ml: float = MAX_VOL_ML,
                           suv_factor: float = SUV_FACTOR):
    """Remove bone-dominated, low-grade FDG components that do not overlap PSMA disease (pure numpy).

    Args:
        fdg_mask: bool array, harmonised FDG prediction on the FDG grid.
        pet: FDG PET array in SUVbw g/mL, same grid (for per-component SUVmax).
        bone_mask: bool array, totseg bone labels on the FDG grid.
        psma_mask: bool array, harmonised PSMA prediction resampled onto the FDG grid.
        voxel_ml: FDG voxel volume in mL (prod(spacing mm)/1000).
        liver_suvmean: FDG liver SUVmean in SUVbw g/mL (totseg label 5 eroded 2 voxels).
        min_frac_bone: minimum share of component voxels in bone (default 0.80).
        max_vol_ml: "small" volume in mL (default 2.0).
        suv_factor: low-grade threshold factor x liver SUVmean (default 2.0).
    Returns:
        (filtered_mask, removed_mask, info): filtered = fdg_mask minus removed components;
        info = {"n_removed": int, "removed_ml": float} in mL.
    """
    # 26-connectivity, same as sitk.ConnectedComponent(fullyConnected=True) used in discordance_local
    lab, n_lab = ndi.label(np.asarray(fdg_mask) > 0, structure=np.ones((3, 3, 3)))
    filtered = np.array(fdg_mask, dtype=bool, copy=True)  # start from the input mask
    removed = np.zeros_like(filtered)
    n_removed, removed_vox = 0, 0
    for i in range(1, n_lab + 1):
        comp = lab == i
        n_vox = int(comp.sum())
        if n_vox == 0:
            continue
        vol_ml = n_vox * voxel_ml  # mL from voxel count (AGENTS.md rule 8)
        frac_bone = float((comp & bone_mask).sum()) / n_vox  # share of voxels inside bone labels
        suvmax = float(pet[comp].max())  # peak SUVbw g/mL inside the component
        overlaps_psma = bool((comp & psma_mask).any())  # PSMA-concordant disease must never be removed
        if (frac_bone >= min_frac_bone  # (a) bone-dominated
                and (vol_ml < max_vol_ml and suvmax < suv_factor * liver_suvmean)  # (b) small AND low-grade: a small but hot bone focus may be a true metastasis, keep it
                and not overlaps_psma):  # (c) not PSMA-concordant
            filtered[comp] = False
            removed[comp] = True
            n_removed += 1
            removed_vox += n_vox
    info = {"n_removed": n_removed, "removed_ml": removed_vox * voxel_ml}
    return filtered, removed, info


def main():
    bone_ids = bone_label_ids(json.loads(LABELS_JSON.read_text()))  # e.g. 25 sacrum, 91 skull, 116 sternum
    done = set(pd.read_csv(OUT).patient) if os.path.exists(OUT) else set()  # resumable: skip finished patients (E19)
    zips = {}
    for n in range(1, 101):
        pid = f"train_{n:04d}"
        if pid in done:
            continue
        t0 = time.time()
        with tempfile.TemporaryDirectory() as tmp:  # raw imaging never persists on disk (AGENTS.md rule 6)
            url = zip_for(n)
            if url not in zips:
                zips = {url: RemoteZip(url, timeout=120)}  # one RemoteZip per 20-patient batch
            z = zips[url]
            try:
                for tr in ["PSMA", "FDG"]:
                    for f in ["PET.nii.gz", "TTB.nii.gz", "totseg_24.nii.gz", "rigid.tfm", "threshold.json"]:
                        open(f"{tmp}/{tr}_{f}", "wb").write(z.read(f"{pid}/{tr}/{f}"))
                    for k in range(4):  # rclone occasionally fails transiently (train_0001 first run)
                        if subprocess.run([*pred_copy_cmd(), f"{pred_root()}/{pid}_{tr}.nii.gz",
                                           f"{tmp}/{tr}_pred.nii.gz"], stderr=subprocess.DEVNULL).returncode == 0:
                            break
                        time.sleep(10)
                    else:
                        raise RuntimeError("rclone failed 4x")
            except Exception as e:
                print("skip", pid, repr(e)[:120], flush=True)
                continue
            I = {}
            for tr in ["PSMA", "FDG"]:
                pet = sitk.ReadImage(f"{tmp}/{tr}_PET.nii.gz", sitk.sitkFloat32)
                g = lambda f: sitk.Cast(sitk.Resample(sitk.ReadImage(f"{tmp}/{tr}_{f}"), pet, sitk.Transform(),
                                                       sitk.sitkNearestNeighbor, 0) > 0, sitk.sitkUInt8)
                thr = json.load(open(f"{tmp}/{tr}_threshold.json"))["suv_threshold"]
                pred = g("pred.nii.gz")
                I[tr] = dict(pet=pet, thr=thr, expert=g("TTB.nii.gz"), raw=pred, harm=harmonise(pred, pet, thr),
                             org=g("totseg_24.nii.gz"),  # binary union of all organs: used only for registration-direction check
                             org_lab=sitk.Resample(sitk.ReadImage(f"{tmp}/{tr}_totseg_24.nii.gz"), pet, sitk.Transform(),
                                                   sitk.sitkNearestNeighbor, 0),  # E21: keep LABELS (liver=5, bones); g() binarises
                             tfm=sitk.ReadTransform(f"{tmp}/{tr}_rigid.tfm"))
            P, F = I["PSMA"], I["FDG"]
            # same transform choice as discordance_local: best organ-mask Dice among the 4 candidates
            cands = {"fdg_tfm": F["tfm"], "fdg_tfm_inv": F["tfm"].GetInverse(),
                     "psma_tfm": P["tfm"], "psma_tfm_inv": P["tfm"].GetInverse()}
            scores = {k: dice(to_psma(F["org"], P["pet"], t), P["org"]) for k, t in cands.items()}
            best = max(scores, key=scores.get)
            T = cands[best]  # maps FDG space -> PSMA space
            vml_p = float(np.prod(P["pet"].GetSpacing()) / 1000)  # PSMA voxel volume, mL
            vml_f = float(np.prod(F["pet"].GetSpacing()) / 1000)  # FDG voxel volume, mL
            petf = sitk.GetArrayViewFromImage(F["pet"])  # FDG PET, SUVbw g/mL, FDG grid
            orgf = sitk.GetArrayFromImage(F["org_lab"]).astype(np.int64)  # TotalSegmentator labels on the FDG grid
            # FDG liver SUVmean: totseg label 5 eroded 2 voxels, same construction as discordance_local's PSMA liver
            liver = sitk.GetArrayFromImage(sitk.BinaryErode(
                sitk.Cast(sitk.GetImageFromArray((orgf == 5).astype(np.uint8)), sitk.sitkUInt8), [2, 2, 2])) > 0
            liver_suvmean = float(petf[liver].mean()) if liver.any() else float("nan")
            assert np.isfinite(liver_suvmean), f"{pid}: liver label missing (E21)"
            bone_mask = np.isin(orgf, list(bone_ids))  # bone labels on the FDG grid
            harm_f = sitk.GetArrayFromImage(F["harm"]) > 0  # harmonised FDG prediction, FDG grid
            # harmonised PSMA disease on the FDG grid: inverse of the discordance FDG->PSMA mapping (same correspondence)
            psma_in_fdg = sitk.GetArrayFromImage(to_psma(P["harm"], F["pet"], T.GetInverse(), nn=True)) > 0
            filtered, removed, info = filter_bone_components(harm_f, petf, bone_mask, psma_in_fdg, vml_f, liver_suvmean)
            filt_img = sitk.GetImageFromArray(filtered.astype(np.uint8))
            filt_img.CopyInformation(F["pet"])  # SimpleITK: method on the image, not a module function
            filt_in_psma = sitk.GetArrayFromImage(to_psma(filt_img, P["pet"], T)) > 0  # filtered FDG in PSMA space, like discordance
            harm_p_img = P["harm"]
            row = dict(patient=pid, tfm=best, organ_dice=round(scores[best], 3),
                       fdg_liver_suvmean=round(liver_suvmean, 4) if np.isfinite(liver_suvmean) else liver_suvmean,
                       n_removed=info["n_removed"], removed_ml=round(info["removed_ml"], 4),
                       removed_expert_ml=round(float((removed & (sitk.GetArrayFromImage(F["expert"]) > 0)).sum()) * vml_f, 4),
                       fdg_dice_filtered=round(dice(filt_img, F["expert"]), 4), seconds=round(time.time() - t0, 1))
            for mm in (5, 10, 15):  # discordance with the filtered FDG mask, PSMA side = harmonised (as in "harm" rows)
                psma_d = sitk.GetArrayFromImage(dilate(harm_p_img, float(mm))) > 0
                row[f"filtered_discordant_ml_m{mm}"] = round(float((filt_in_psma & ~psma_d).sum()) * vml_p, 4)
            pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(pid, best, row["organ_dice"], "removed", row["n_removed"], f"({row['removed_ml']:.2f} mL)",
                  "disc m10", row["filtered_discordant_ml_m10"], row["seconds"], "s", flush=True)
    assert os.path.exists(OUT), f"{OUT} missing — every patient was skipped (E19)"
    df = pd.read_csv(OUT)
    assert len(df) == 100, f"expected 100 patients in {OUT}, got {len(df)} (E19)"  # a skipped patient must stop the pass
    print(f"patients: {len(df)} (assert 100 OK)")


if __name__ == "__main__":  # importable helpers (filter_bone_components) without re-running the streaming pass
    main()
