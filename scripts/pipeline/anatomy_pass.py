"""Streaming pass: per-lesion anatomy (PSMA + FDG, organ, criterion status) and labelled MIPs for the reporter.

Per patient and label source (expert / raw / harm / harm_nx = harm with model-only regions removed), in PSMA space with the registration direction already chosen
in drive_sync/eval/discordance.csv (column tfm) and the 10 mm margin of the main analysis:
  drive_sync/eval/anatomy_psma.csv  one row per PSMA lesion (id P<k>, organ, region, SUVmax, mL, flags, in_expert)
  drive_sync/eval/anatomy_fdg.csv   one row per FDG lesion (id F<k>, organ, region, FDG SUVmax, mL, discordant mL, status)
  drive_sync/eval/anatomy_organs.csv per tracer x organ background SUVmean/SUVmax (expert lesions excluded)
  drive_sync/mips/<patient>_<tracer>_fused.png  3 coronal PET/CT fusion slices per tracer (PET2Rep-style)
  drive_sync/mips/<patient>_<source>.png   PSMA | FDG coronal MIPs with the same IDs (derived 2D renders; AGENTS.md rule 6 exception)
Streaming as scripts/pipeline/discordance_local.py: Zenodo HTTP range + rclone into a temp dir, nothing volumetric kept. Resumable.
Usage: .venv/bin/python scripts/pipeline/anatomy_pass.py [--only train_0001]
"""
import sys as _sys  # src on the path when run from the repo root
_sys.path.insert(0, "src")
from petct.stream import pred_copy_cmd, pred_root  # local folder (PETCT_PRED_DIR) or Google Drive via rclone
import argparse, json, os, subprocess, sys, tempfile, time
import numpy as np, pandas as pd, SimpleITK as sitk
from remotezip import RemoteZip
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # sibling pipeline scripts (discordance_local)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "evaluation"))  # noextra_ablation lives in scripts/evaluation/
from discordance_local import zip_for, dilate, harmonise, to_psma  # identical definitions to the main analysis
from noextra_ablation import drop_extra  # 'cleaned' masks: model components with no expert overlap removed
from petct.anatomy import fdg_lesions, organ_uptake, psma_lesions, render_fused, render_mip
from petct.runlog import get_logger
from petct.config import load_config  # paths and parameters from configs/pipeline.yaml

log = get_logger("anatomy_pass")
CFG = load_config()  # published settings unless configs/pipeline.yaml is edited
EVAL = CFG["paths"]["eval_dir"]  # drive_sync/eval
OUT_P, OUT_F, MIPS = f"{EVAL}/anatomy_psma.csv", f"{EVAL}/anatomy_fdg.csv", CFG["paths"]["mips_dir"]  # tables + MIP folder
OUT_O = f"{EVAL}/anatomy_organs.csv"  # per-organ background uptake, both tracers
MARGIN_MM = float(CFG["registration"]["margin_mm"])  # 10.0 mm: registration tolerance of the main analysis
NAMES = {int(k): v for k, v in json.load(open("data_meta/totseg_v2_total_labels.json")).items()}


def fetch(z, pid, tmp):
    """Write PET/TTB/totseg/rigid/threshold for both tracers from the zip and the predictions from Drive into tmp."""
    for tr in ["PSMA", "FDG"]:
        for f in ["PET.nii.gz", "CT.nii.gz", "TTB.nii.gz", "totseg_24.nii.gz", "rigid.tfm", "threshold.json"]:
            open(f"{tmp}/{tr}_{f}", "wb").write(z.read(f"{pid}/{tr}/{f}"))
        for _ in range(4):  # rclone fails transiently now and then
            if subprocess.run([*pred_copy_cmd(), f"{pred_root()}/{pid}_{tr}.nii.gz",
                               f"{tmp}/{tr}_pred.nii.gz"], stderr=subprocess.DEVNULL).returncode == 0:
                break
            time.sleep(10)
        else:
            raise RuntimeError("rclone failed 4x")


def main(only=None):
    """Run the pass for all 100 patients (or one), appending per patient so a crash loses at most one."""
    os.makedirs(MIPS, exist_ok=True)
    base = pd.read_csv(f"{EVAL}/discordance.csv").set_index("patient")  # registration direction chosen by the measure stage
    done = set(pd.read_csv(OUT_P).patient) if os.path.exists(OUT_P) and not only else set()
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
            P, F = {}, {}
            for tr, D in (("PSMA", P), ("FDG", F)):
                pet = sitk.ReadImage(f"{tmp}/{tr}_PET.nii.gz", sitk.sitkFloat32)
                g = lambda f: sitk.Cast(sitk.Resample(sitk.ReadImage(f"{tmp}/{tr}_{f}"), pet, sitk.Transform(),
                                                      sitk.sitkNearestNeighbor, 0) > 0, sitk.sitkUInt8)
                thr = json.load(open(f"{tmp}/{tr}_threshold.json"))["suv_threshold"]
                pred = g("pred.nii.gz")
                exp, harm = g("TTB.nii.gz"), harmonise(pred, pet, thr)
                D.update(pet=pet, expert=exp, raw=pred, harm=harm, harm_nx=drop_extra(harm, exp),  # harm_nx = oracle-cleaned
                         tfm=sitk.ReadTransform(f"{tmp}/{tr}_rigid.tfm"))
            b = base.loc[pid]
            T = {"fdg_tfm": F["tfm"], "fdg_tfm_inv": F["tfm"].GetInverse(), "psma_tfm": P["tfm"],
                 "psma_tfm_inv": P["tfm"].GetInverse()}[b.tfm]  # same direction as discordance.csv
            org = sitk.GetArrayFromImage(sitk.Resample(sitk.ReadImage(f"{tmp}/PSMA_totseg_24.nii.gz"), P["pet"],
                                                       sitk.Transform(), sitk.sitkNearestNeighbor, 0)).astype(np.int64)
            sp = P["pet"].GetSpacing()  # (x, y, z) mm
            petp = sitk.GetArrayFromImage(P["pet"])
            fpet = sitk.GetArrayFromImage(to_psma(F["pet"], P["pet"], T, nn=False))  # FDG SUV in PSMA space (linear)
            ro = []  # organ uptake + fused slices: per tracer, in its own space (no registration), source-independent
            for tr, D, vmax in (("PSMA", P, 15.0), ("FDG", F, 8.0)):
                petg = sitk.GetArrayFromImage(D["pet"])
                orgt = sitk.GetArrayFromImage(sitk.Resample(sitk.ReadImage(f"{tmp}/{tr}_totseg_24.nii.gz"), D["pet"],
                                                            sitk.Transform(), sitk.sitkNearestNeighbor, 0)).astype(np.int64)
                ro += [dict(patient=pid, tracer=tr, **r) for r in organ_uptake(petg, orgt, NAMES, D["pet"].GetSpacing(),
                                                                               sitk.GetArrayFromImage(D["expert"]) > 0)]
                ct = sitk.GetArrayFromImage(sitk.Resample(sitk.ReadImage(f"{tmp}/{tr}_CT.nii.gz", sitk.sitkFloat32), D["pet"],
                                                          sitk.Transform(), sitk.sitkLinear, -1000))  # CT onto the PET grid
                render_fused(ct, petg, D["pet"].GetSpacing(), f"{MIPS}/{pid}_{tr}_fused.png", tr, vmax)
            pd.DataFrame(ro).to_csv(OUT_O, mode="a", header=not os.path.exists(OUT_O), index=False)
            rp, rf = [], []
            pexp = sitk.GetArrayFromImage(P["expert"]) > 0  # expert masks, for the per-lesion in_expert flag
            fexp = sitk.GetArrayFromImage(to_psma(F["expert"], P["pet"], T)) > 0
            for src in ("expert", "raw", "harm", "harm_nx"):
                pm = sitk.GetArrayFromImage(P[src]) > 0
                fm = sitk.GetArrayFromImage(to_psma(F[src], P["pet"], T)) > 0
                pdil = sitk.GetArrayFromImage(dilate(P[src], MARGIN_MM)) > 0
                prows, pids = psma_lesions(pm, petp, org, NAMES, sp, b.psma_liver_suvmean)
                frows, fids = fdg_lesions(fm, fpet, pdil, org, NAMES, sp)
                render_mip(petp, fpet, pids, fids, prows, frows, sp, f"{MIPS}/{pid}_{src}.png")
                for k, r in enumerate(prows, 1):
                    r["in_expert"] = bool(pexp[pids == k].any())  # False = model-only region (possible false positive)
                for k, r in enumerate(frows, 1):
                    r["in_expert"] = bool(fexp[fids == k].any())
                rp += [dict(patient=pid, source=src, **r) for r in prows]
                rf += [dict(patient=pid, source=src, **r) for r in frows]
            for rows, out in ((rp, OUT_P), (rf, OUT_F)):
                if rows:
                    pd.DataFrame(rows).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
            log.info("%s psma %d fdg %d lesions (3 sources) %.0f s", pid, len(rp), len(rf), time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--only"); a = ap.parse_args()
    main(a.only)
