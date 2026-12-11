"""Per-patient FDG+/PSMA- discordance and simplified LuPSMA eligibility on DEEP-PSMA: expert vs LesionTracer (raw, harmonised).

Streaming: PET/TTB/totseg/rigid.tfm read from Zenodo by HTTP range (remotezip), predictions from Drive (rclone), into a temp dir
deleted after each patient; only the result CSV stays on the Mac (AGENTS.md: no raw imaging stored).
Definitions (documented in docs/RESULTS_discordance.md):
- harmonised prediction = dilate(pred, 7 mm) AND SUV >= DEEP-PSMA per-scan threshold (DEEP-PSMA baseline-style expand+threshold).
- FDG mask mapped to PSMA space with rigid.tfm; direction chosen by best organ-mask (totseg>0) Dice, logged per patient.
- FDG+/PSMA- = FDG disease outside PSMA disease dilated by 10 mm (registration tolerance); discordant if >= 1 mL.
- eligible = PSMA SUVmax within PSMA disease >= 20 AND not discordant (simplified TheraP-style rule).
Resumable: skips patients already in the output CSV.
"""
import sys as _sys  # src on the path when run from the repo root
_sys.path.insert(0, "src")
from petct.stream import pred_copy_cmd, pred_root  # local folder (PETCT_PRED_DIR) or Google Drive via rclone
from petct.config import load_config  # paths and parameters from configs/pipeline.yaml
import os, subprocess, tempfile, time
import numpy as np, pandas as pd, SimpleITK as sitk
from remotezip import RemoteZip

CFG = load_config()  # published settings unless configs/pipeline.yaml is edited
OUT = os.path.join(CFG["paths"]["eval_dir"], "discordance.csv")  # drive_sync/eval/discordance.csv
ZENODO_RECORD = CFG["data"]["deep_psma_zenodo_record"]  # 15281784 (DEEP-PSMA)
N_PATIENTS = CFG["data"]["n_patients"]  # 100
HARM_DILATE_MM = float(CFG["harmonisation"]["dilate_mm"])  # 7.0 mm widening before the per-scan SUV threshold
MARGINS_MM = tuple(CFG["registration"]["margins_sensitivity_mm"])  # (5, 10, 15) registration tolerances


def zip_for(n):
    """Zenodo URL of the DEEP-PSMA zip that holds patient number n (20 patients per zip: 0001-0020, 0021-0040, ...)."""
    lo = (n - 1) // 20 * 20 + 1  # first patient number in the zip
    return f"https://zenodo.org/api/records/{ZENODO_RECORD}/files/{lo:04d}-{lo+19:04d}.zip/content"

def dilate(img, mm):
    """Binary dilation by a physical distance (mm) using a signed Maurer distance map."""
    dm = sitk.SignedMaurerDistanceMap(sitk.Cast(img > 0, sitk.sitkUInt8), insideIsPositive=False, squaredDistance=False, useImageSpacing=True)
    return sitk.Cast(dm <= mm, sitk.sitkUInt8)

def harmonise(pred, pet, thr):
    """Harmonised mask: model mask widened by HARM_DILATE_MM (7 mm), kept where PET SUV >= thr (per-scan threshold, SUVbw)."""
    return sitk.Cast(sitk.And(dilate(pred, HARM_DILATE_MM), sitk.Cast(pet >= thr, sitk.sitkUInt8)), sitk.sitkUInt8)

def to_psma(img, psma_ref, tfm, nn=True):
    return sitk.Resample(img, psma_ref, tfm, sitk.sitkNearestNeighbor if nn else sitk.sitkLinear, 0)

def dice(a, b):
    a, b = sitk.GetArrayViewFromImage(a) > 0, sitk.GetArrayViewFromImage(b) > 0
    return 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)

def main():
    global zips
    done = set(pd.read_csv(OUT).patient) if os.path.exists(OUT) else set()
    zips = {}
    for n in range(1, N_PATIENTS + 1):
        pid = f"train_{n:04d}"
        if pid in done: continue
        t0 = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            url = zip_for(n)
            if url not in zips: zips = {url: RemoteZip(url, timeout=120)}
            z = zips[url]
            try:
                for tr in ["PSMA", "FDG"]:
                    for f in ["PET.nii.gz", "TTB.nii.gz", "totseg_24.nii.gz", "rigid.tfm", "threshold.json"]:
                        open(f"{tmp}/{tr}_{f}", "wb").write(z.read(f"{pid}/{tr}/{f}"))
                    for k in range(4):  # rclone occasionally fails transiently (train_0001 first run)
                        if subprocess.run([*pred_copy_cmd(), f"{pred_root()}/{pid}_{tr}.nii.gz", f"{tmp}/{tr}_pred.nii.gz"], stderr=subprocess.DEVNULL).returncode == 0: break
                        time.sleep(10)
                    else: raise RuntimeError("rclone failed 4x")
            except Exception as e:
                print("skip", pid, repr(e)[:120], flush=True); continue
            import json
            I = {}
            for tr in ["PSMA", "FDG"]:
                pet = sitk.ReadImage(f"{tmp}/{tr}_PET.nii.gz", sitk.sitkFloat32)
                g = lambda f: sitk.Cast(sitk.Resample(sitk.ReadImage(f"{tmp}/{tr}_{f}"), pet, sitk.Transform(), sitk.sitkNearestNeighbor, 0) > 0, sitk.sitkUInt8)
                thr = json.load(open(f"{tmp}/{tr}_threshold.json"))["suv_threshold"]
                pred = g("pred.nii.gz")
                I[tr] = dict(pet=pet, thr=thr, expert=g("TTB.nii.gz"), raw=pred, harm=harmonise(pred, pet, thr), org=g("totseg_24.nii.gz"),
                             tfm=sitk.ReadTransform(f"{tmp}/{tr}_rigid.tfm"))
            P, F = I["PSMA"], I["FDG"]
            # pick the transform/direction that best aligns FDG organs onto PSMA organs
            cands = {"fdg_tfm": F["tfm"], "fdg_tfm_inv": F["tfm"].GetInverse(), "psma_tfm": P["tfm"], "psma_tfm_inv": P["tfm"].GetInverse()}
            scores = {k: dice(to_psma(F["org"], P["pet"], t), P["org"]) for k, t in cands.items()}
            best = max(scores, key=scores.get); T = cands[best]
            vml = np.prod(P["pet"].GetSpacing()) / 1000
            petp = sitk.GetArrayViewFromImage(P["pet"])
            row = dict(patient=pid, tfm=best, organ_dice=round(scores[best], 3), psma_thr=P["thr"], fdg_thr=F["thr"])
            # liver SUVmean on PSMA PET (TotalSegmentator v2 label 5, eroded 2 voxels) for VISION-style "uptake > liver"
            liver = sitk.GetArrayFromImage(sitk.BinaryErode(sitk.Cast(sitk.GetImageFromArray((sitk.GetArrayFromImage(sitk.Resample(sitk.ReadImage(f"{tmp}/PSMA_totseg_24.nii.gz"), P["pet"], sitk.Transform(), sitk.sitkNearestNeighbor, 0)) == 5).astype(np.uint8)), sitk.sitkUInt8), [2, 2, 2])) > 0
            row["psma_liver_suvmean"] = float(petp[liver].mean()) if liver.any() else float("nan")
            for src in ["expert", "raw", "harm"]:
                fdg_in_psma = sitk.GetArrayFromImage(to_psma(F[src], P["pet"], T)) > 0
                psma = sitk.GetArrayFromImage(P[src]) > 0
                row[f"{src}_psma_ttb_ml"] = psma.sum() * vml
                row[f"{src}_fdg_ttb_ml"] = (sitk.GetArrayViewFromImage(F[src]) > 0).sum() * np.prod(F["pet"].GetSpacing()) / 1000
                for mm in MARGINS_MM:  # registration-tolerance sensitivity (5, 10, 15 mm)
                    psma_d = sitk.GetArrayFromImage(dilate(P[src], float(mm))) > 0
                    row[f"{src}_discordant_ml_m{mm}"] = (fdg_in_psma & ~psma_d).sum() * vml
                row[f"{src}_psma_suvmax"] = float(petp[psma].max()) if psma.any() else 0.0
                # per-lesion SUVmax for "measurable" PSMA lesions (>= 0.5 mL ~ 1 cm sphere): TheraP min-SUVmax and VISION liver rules
                lab = sitk.GetArrayFromImage(sitk.ConnectedComponent(P[src], True))
                mx = []
                for i in range(1, lab.max() + 1):
                    m = lab == i
                    if m.sum() * vml >= 0.5: mx.append(float(petp[m].max()))
                row[f"{src}_n_measurable"] = len(mx)
                row[f"{src}_min_lesion_suvmax"] = min(mx) if mx else float("nan")
                row[f"{src}_n_lesions_below_liver"] = sum(v <= row["psma_liver_suvmean"] for v in mx)
            for tr in ["PSMA", "FDG"]:  # Dice of harmonised prediction (sanity vs per-scan table)
                row[f"dice_harm_{tr}"] = dice(I[tr]["harm"], I[tr]["expert"]); row[f"dice_raw_{tr}"] = dice(I[tr]["raw"], I[tr]["expert"])
            row["seconds"] = round(time.time() - t0, 1)
            pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(pid, best, row["organ_dice"], "disc exp/raw/harm", round(row["expert_discordant_ml_m10"]), round(row["raw_discordant_ml_m10"]), round(row["harm_discordant_ml_m10"]), row["seconds"], "s", flush=True)


if __name__ == "__main__":  # importable helpers (lesions_and_regqc.py) without re-running the analysis
    main()
