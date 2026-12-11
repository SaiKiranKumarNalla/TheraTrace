"""DEEP-PSMA per-lesion radiomics on standardised masks, labelled detected / missed / false_positive.

WHY (domain shift): are LesionTracer failures on DEEP-PSMA explained by lesions that look
different from the autoPET training lesions? For every expert lesion (26-connected,
>= 1 mL) in PSMA and FDG we compute standardise_mask (EANM 41%-of-SUVmax, src/petct/stdmask.py)
+ radiomics_features with the SAME settings as the autoPET stdmask run (configs/data.yaml:
binWidth 0.25 SUVbw, 2 mm isotropic resampling, min_volume_ml 1.0 mL) and label it
"detected" (overlap IoU > 0.1 with the harmonised prediction) or "missed"; every
harmonised-prediction component with no expert overlap at all is a "false_positive" row.
scripts/radiomics/domain_shift.py then compares these features against the autoPET stdmask run.

Streaming exactly like scripts/pipeline/discordance_local.py / bone_fp_filter.py: PET/TTB/totseg/
rigid.tfm read from Zenodo by HTTP range (zip_for), predictions from Drive via rclone with
4 retries, temp dir per patient deleted afterwards (AGENTS.md rule 6: no raw imaging on the
Mac), resumable append to drive_sync/eval/deep_psma_radiomics.csv (skip patients already
present). The patient count is asserted == 100 at the end (ERRORS.md E19).

Columns: patient, tracer, lesion, status, organ, vol_ml, then all original_* radiomics
features. vol_ml is the expert-lesion volume for detected/missed rows and the
prediction-component volume for false_positive rows (mL).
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
import yaml
from remotezip import RemoteZip

sys.path.insert(0, "src")  # petct on path when run from repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))  # discordance_local lives in scripts/pipeline/
from discordance_local import harmonise, zip_for  # reuse the exact streaming + harmonisation helpers
from petct.features import assign_organs, label_lesions, radiomics_features  # 26-conn labelling, organs, pyradiomics
from petct.stdmask import standardise_mask  # EANM 41%-of-SUVmax sub-volume

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT = "drive_sync/eval/deep_psma_radiomics.csv"
LABELS_JSON = REPO_ROOT / "data_meta" / "totseg_v2_total_labels.json"
# same radiomics settings as the autoPET stdmask Kaggle run (kernel_main._load_cfg reads the same file)
CFG = yaml.safe_load((REPO_ROOT / "configs" / "data.yaml").read_text())

MIN_VOL_ML = 1.0  # expert lesions / FP components below 1 mL are skipped (radiomics.min_volume_ml floor, IBSI)
IOU_DETECTED = 0.1  # expert lesion counts as detected when IoU with the harmonised prediction exceeds this
BASE_COLUMNS = ["patient", "tracer", "lesion", "status", "organ", "vol_ml"]  # fixed leading columns


def to_xyz(img) -> tuple[np.ndarray, tuple[float, float, float]]:
    """sitk.Image -> (numpy array in petct (x, y, z) axis order, spacing (sx, sy, sz) in mm).

    WHY: petct.features / petct.stdmask work on numpy arrays with one spacing entry per
    numpy axis; ``sitk.GetArrayFromImage`` returns (z, y, x), so the axes are reversed
    here and the sitk spacing (x, y, z) then matches the numpy axes one-to-one.

    Args:
        img: sitk.Image.
    Returns:
        ``(arr, spacing)`` with arr in (x, y, z) numpy axis order and spacing in mm per
        numpy axis.
    """
    arr = sitk.GetArrayFromImage(img)  # (z, y, x)
    return np.transpose(arr, (2, 1, 0)), tuple(float(s) for s in img.GetSpacing())  # -> (x, y, z), (sx, sy, sz) mm


def scan_lesion_rows(patient: str, tracer: str, pet: np.ndarray, expert: np.ndarray, harm: np.ndarray,
                     organ_seg: np.ndarray, spacing_mm: tuple[float, float, float], cfg: dict,
                     organ_names: dict[int, str], min_vol_ml: float = MIN_VOL_ML,
                     iou_detected: float = IOU_DETECTED) -> list[dict]:
    """All radiomics rows of one scan: expert lesions (detected/missed) + false-positive components.

    Args:
        patient: patient id, e.g. "train_0001".
        tracer: "PSMA" or "FDG".
        pet: PET volume in SUVbw g/mL, numpy axis order (x, y, z).
        expert: expert lesion mask (TTB), non-zero = lesion, same grid as pet.
        harm: harmonised prediction (dilate 7 mm AND SUV >= per-scan threshold), same grid.
        organ_seg: integer totseg organ segmentation, 0 = background, same grid.
        spacing_mm: voxel size (sx, sy, sz) in mm, one per numpy axis.
        cfg: parsed configs/data.yaml (radiomics block = autoPET stdmask settings).
        organ_names: mapping totseg label id -> organ name (data_meta/totseg_v2_total_labels.json).
        min_vol_ml: volume floor in mL (default 1.0); smaller components are skipped.
        iou_detected: IoU threshold above which an expert lesion is "detected" (default 0.1).
    Returns:
        List of row dicts with keys patient, tracer, lesion (26-conn component id),
        status ("detected"/"missed" for expert lesions, "false_positive" for
        harmonised-prediction components with zero expert overlap), organ (totseg name),
        vol_ml (mL; expert-lesion volume for expert rows, component volume for FP rows)
        plus all original_* pyradiomics feature keys (NaN when radiomics_features
        returned {}, e.g. a std41 variant below min_volume_ml).
    """
    spacing = tuple(float(s) for s in spacing_mm)
    voxel_ml = float(np.prod(spacing)) / 1000.0  # one voxel in mL (AGENTS.md rule 8)
    pet = np.asarray(pet, dtype=np.float64)
    expert_bool = np.asarray(expert) != 0
    harm_bool = np.asarray(harm) != 0
    organ_seg = np.asarray(organ_seg)
    rows: list[dict] = []
    # --- expert lesions ------------------------------------------------------
    labels, n = label_lesions(expert_bool)  # 26-connected components, ids 1..n
    organs = assign_organs(labels, organ_seg, organ_names)  # {lesion id: organ name}
    for lab in range(1, n + 1):
        comp = labels == lab  # boolean mask of this expert lesion
        vol_ml = float(np.count_nonzero(comp)) * voxel_ml  # mL
        if vol_ml < min_vol_ml:
            continue  # below the 1 mL floor: texture would be discretisation noise
        inter = int(np.count_nonzero(comp & harm_bool))
        union = int(np.count_nonzero(comp | harm_bool))
        iou = inter / union if union else 0.0  # overlap with the harmonised prediction
        status = "detected" if iou > iou_detected else "missed"
        std = standardise_mask(pet, comp)  # EANM 41%-of-SUVmax sub-volume of this lesion
        feats = radiomics_features(pet, std.astype(np.uint8), spacing, cfg)  # {} -> NaN columns downstream
        rows.append({"patient": patient, "tracer": tracer, "lesion": int(lab), "status": status,
                     "organ": organs.get(int(lab), "other_soft_tissue"), "vol_ml": vol_ml, **feats})
    # --- false positives: harmonised-prediction components with NO expert overlap
    plabels, pn = label_lesions(harm_bool)  # 26-connected components of the harmonised prediction
    porgans = assign_organs(plabels, organ_seg, organ_names)
    for lab in range(1, pn + 1):
        comp = plabels == lab
        if np.any(comp & expert_bool):
            continue  # overlaps expert disease -> not a false positive
        vol_ml = float(np.count_nonzero(comp)) * voxel_ml  # mL
        if vol_ml < min_vol_ml:
            continue
        std = standardise_mask(pet, comp)  # 41% threshold inside the predicted component
        feats = radiomics_features(pet, std.astype(np.uint8), spacing, cfg)
        rows.append({"patient": patient, "tracer": tracer, "lesion": int(lab), "status": "false_positive",
                     "organ": porgans.get(int(lab), "other_soft_tissue"), "vol_ml": vol_ml, **feats})
    return rows


def append_rows(rows: list[dict], out: str, columns: list[str]) -> list[str]:
    """Append one patient's rows to the CSV (durable after every patient) and widen the header if needed.

    Args:
        rows: row dicts from ``scan_lesion_rows``.
        out: target CSV path (header written only when the file is new).
        columns: persistent column list (BASE_COLUMNS + feature keys seen so far).
    Returns:
        The possibly extended column list. Rows are reindexed to ``columns``; if new
        feature keys appear (pyradiomics omits failed features per lesion), the whole
        file is rewritten once with the widened header so the CSV never goes ragged
        (E17 lesson, same as kernel_main._append_rows).
    """
    df = pd.DataFrame(rows)
    new_keys = [c for c in df.columns if c not in columns]
    columns = columns + sorted(new_keys)
    if new_keys and os.path.exists(out):
        # widen the header: concat aligns by column name, old rows get NaN in the new columns
        pd.concat([pd.read_csv(out), df], ignore_index=True).to_csv(out, index=False)
        return columns
    df = df.reindex(columns=columns)  # uniform width -> no ragged CSV
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, mode="a", header=not os.path.exists(out), index=False)
    return columns


def main():
    """Stream all 100 DEEP-PSMA patients (PSMA + FDG) and append per-lesion radiomics rows, resumably."""
    organ_names = {int(k): v for k, v in json.loads(LABELS_JSON.read_text()).items()}  # totseg label -> name
    done = set(pd.read_csv(OUT).patient) if os.path.exists(OUT) else set()  # resume: skip finished patients
    zips = {}
    columns = list(BASE_COLUMNS)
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
            rows = []
            for tr in ["PSMA", "FDG"]:
                pet_img = sitk.ReadImage(f"{tmp}/{tr}_PET.nii.gz", sitk.sitkFloat32)
                # resample every overlay onto the PET grid first (same as discordance_local's g())
                g = lambda f: sitk.Cast(sitk.Resample(sitk.ReadImage(f"{tmp}/{tr}_{f}"), pet_img,
                                                      sitk.Transform(), sitk.sitkNearestNeighbor, 0) > 0, sitk.sitkUInt8)
                thr = json.load(open(f"{tmp}/{tr}_threshold.json"))["suv_threshold"]  # per-scan SUV threshold
                pred = g("pred.nii.gz")
                harm = harmonise(pred, pet_img, thr)  # dilate 7 mm AND SUV >= threshold
                pet, spacing = to_xyz(pet_img)  # numpy (x,y,z), spacing (sx,sy,sz) mm
                expert, _ = to_xyz(g("TTB.nii.gz"))
                harm_a, _ = to_xyz(harm)
                org, _ = to_xyz(g("totseg_24.nii.gz"))
                rows += scan_lesion_rows(pid, tr, pet, expert, harm_a, org, spacing, CFG, organ_names)
            if rows:
                columns = append_rows(rows, OUT, columns)  # durable after every patient
            print(pid, len(rows), "rows", round(time.time() - t0, 1), "s", flush=True)
    assert os.path.exists(OUT), f"{OUT} missing — every patient was skipped (E19)"
    df = pd.read_csv(OUT)
    assert df.patient.nunique() == 100, f"expected 100 patients in {OUT}, got {df.patient.nunique()} (E19)"
    print(f"patients: {df.patient.nunique()} (assert 100 OK), rows: {len(df)} -> {OUT}")


if __name__ == "__main__":  # main guard so tests can import scan_lesion_rows / to_xyz without streaming
    main()
