"""Ablation: how many eligibility disagreements remain if the model's EXTRA regions are removed?

For each patient and tracer, model components (26-connectivity) that do not touch the expert mask are deleted
("raw_nx", "harm_nx"); missed expert disease is left as is. All discordance.csv measurements are then recomputed
with the same definitions (scripts/pipeline/discordance_local.py), streaming inputs to a temp dir (no imaging kept).
This is an oracle upper bound: a perfect false-positive filter. Output: drive_sync/eval/discordance_noextra.csv
(resumable). The original discordance.csv is untouched (snapshot tag snapshot-2026-12-01-pre-noextra).
"""
import sys as _sys  # src on the path when run from the repo root
_sys.path.insert(0, "src")
from petct.stream import pred_copy_cmd, pred_root  # local folder (PETCT_PRED_DIR) or Google Drive via rclone
import json, os, subprocess, sys, tempfile, time
import numpy as np, pandas as pd, SimpleITK as sitk
from remotezip import RemoteZip
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pipeline"))  # discordance_local lives in scripts/pipeline/
from discordance_local import zip_for, dilate, harmonise, to_psma, dice

OUT = "drive_sync/eval/discordance_noextra.csv"
SRC = "drive_sync/eval/discordance.csv"  # reuse the chosen transform direction per patient


def drop_extra(model, expert):
    """Keep only model components (26-connected) that overlap the expert mask."""
    lab = sitk.GetArrayFromImage(sitk.ConnectedComponent(model, True))
    keep = np.unique(lab[(lab > 0) & (sitk.GetArrayViewFromImage(expert) > 0)])
    out = sitk.GetImageFromArray(np.isin(lab, keep).astype(np.uint8) * (lab > 0))
    out.CopyInformation(model)
    return out


def measures(row, src, P, F, T, petp, vml):
    fdg_in_psma = sitk.GetArrayFromImage(to_psma(F[src], P["pet"], T)) > 0
    psma = sitk.GetArrayFromImage(P[src]) > 0
    row[f"{src}_psma_ttb_ml"] = psma.sum() * vml
    row[f"{src}_fdg_ttb_ml"] = (sitk.GetArrayViewFromImage(F[src]) > 0).sum() * np.prod(F["pet"].GetSpacing()) / 1000
    for mm in (5, 10, 15):
        psma_d = sitk.GetArrayFromImage(dilate(P[src], float(mm))) > 0
        row[f"{src}_discordant_ml_m{mm}"] = (fdg_in_psma & ~psma_d).sum() * vml
    row[f"{src}_psma_suvmax"] = float(petp[psma].max()) if psma.any() else 0.0
    lab = sitk.GetArrayFromImage(sitk.ConnectedComponent(P[src], True))
    mx = [float(petp[lab == i].max()) for i in range(1, lab.max() + 1) if (lab == i).sum() * vml >= 0.5]
    row[f"{src}_n_measurable"] = len(mx)
    row[f"{src}_min_lesion_suvmax"] = min(mx) if mx else float("nan")
    row[f"{src}_n_lesions_below_liver"] = sum(v <= row["psma_liver_suvmean"] for v in mx)


def main():
    base = pd.read_csv(SRC).set_index("patient")
    done = set(pd.read_csv(OUT).patient) if os.path.exists(OUT) else set()
    zips = {}
    for n in range(1, 101):
        pid = f"train_{n:04d}"
        if pid in done: continue
        t0 = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            url = zip_for(n)
            if url not in zips: zips = {url: RemoteZip(url, timeout=120)}
            try:
                for tr in ["PSMA", "FDG"]:
                    for f in ["PET.nii.gz", "TTB.nii.gz", "rigid.tfm", "threshold.json"]:
                        open(f"{tmp}/{tr}_{f}", "wb").write(zips[url].read(f"{pid}/{tr}/{f}"))
                    for k in range(4):
                        if subprocess.run([*pred_copy_cmd(), f"{pred_root()}/{pid}_{tr}.nii.gz",
                                           f"{tmp}/{tr}_pred.nii.gz"], stderr=subprocess.DEVNULL).returncode == 0: break
                        time.sleep(10)
                    else: raise RuntimeError("rclone failed 4x")
            except Exception as e:
                print("skip", pid, repr(e)[:120], flush=True); continue
            I = {}
            for tr in ["PSMA", "FDG"]:
                pet = sitk.ReadImage(f"{tmp}/{tr}_PET.nii.gz", sitk.sitkFloat32)
                g = lambda f: sitk.Cast(sitk.Resample(sitk.ReadImage(f"{tmp}/{tr}_{f}"), pet, sitk.Transform(), sitk.sitkNearestNeighbor, 0) > 0, sitk.sitkUInt8)
                thr = json.load(open(f"{tmp}/{tr}_threshold.json"))["suv_threshold"]
                exp, pred = g("TTB.nii.gz"), g("pred.nii.gz")
                I[tr] = dict(pet=pet, expert=exp, raw_nx=drop_extra(pred, exp),
                             harm_nx=drop_extra(harmonise(pred, pet, thr), exp), tfm=sitk.ReadTransform(f"{tmp}/{tr}_rigid.tfm"))
            P, F = I["PSMA"], I["FDG"]
            b = base.loc[pid]
            T = {"fdg_tfm": F["tfm"], "fdg_tfm_inv": F["tfm"].GetInverse(), "psma_tfm": P["tfm"], "psma_tfm_inv": P["tfm"].GetInverse()}[b.tfm]
            vml = np.prod(P["pet"].GetSpacing()) / 1000
            petp = sitk.GetArrayViewFromImage(P["pet"])
            row = dict(patient=pid, tfm=b.tfm, organ_dice=b.organ_dice, psma_thr=b.psma_thr, fdg_thr=b.fdg_thr,
                       psma_liver_suvmean=b.psma_liver_suvmean)
            for c in [c for c in base.columns if c.startswith("expert_")]:
                row[c] = b[c]  # expert measurements unchanged
            for src in ["raw_nx", "harm_nx"]:
                measures(row, src, P, F, T, petp, vml)
            for tr in ["PSMA", "FDG"]:
                row[f"dice_harm_nx_{tr}"] = dice(I[tr]["harm_nx"], I[tr]["expert"])
            row["seconds"] = round(time.time() - t0, 1)
            pd.DataFrame([row]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(pid, "disc exp/harm/harm_nx", round(b.expert_discordant_ml_m10, 1), round(b.harm_discordant_ml_m10, 1),
                  round(row["harm_nx_discordant_ml_m10"], 1), row["seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
