"""Stage 1: LesionTracer (autoPET III winner) inference on PSMA and FDG PET/CT, without retraining.

The published predictions were produced on Google Colab (NVIDIA L4, ~100 s per scan, 5 folds, mirroring off) with
the same settings as this script (originally scripts/archive/overnight/run_overnight.py). With a local CUDA GPU
(>= 16 GB recommended) the same command runs offline.

Expected data layout (DEEP-PSMA, Zenodo 10.5281/zenodo.15281784, extracted):
    <data-dir>/train_0001/PSMA/{PET,CT}.nii.gz   <data-dir>/train_0001/FDG/{PET,CT}.nii.gz   ...
LesionTracer weights (Zenodo 14007247) extracted to <model-dir> (folder containing Dataset*/autoPET3_Trainer*).

Output: <out-dir>/<patient>_<tracer>.nii.gz, binary lesion mask on the PET grid. Resumable (existing files skipped).

Usage:
    pip install -r requirements-gpu.txt
    PYTHONPATH=src python scripts/pipeline/segment_lesiontracer.py --data-dir /data/deep_psma --model-dir /data/lesiontracer \\
        --out-dir drive_sync/preds/deep_psma
"""
from __future__ import annotations

import argparse  # command-line options
import pathlib  # paths
import sys  # src on the path
import time  # per-scan timing

import numpy as np
import SimpleITK as sitk

sys.path.insert(0, "src")
from petct.runlog import get_logger  # noqa: E402

log = get_logger("segment_lesiontracer")


def load_inputs(scan: pathlib.Path) -> tuple[sitk.Image, np.ndarray]:
    """Read one scan and build the nnU-Net input (channel 0 = CT on the PET grid in HU, channel 1 = PET SUV).

    Args:
        scan: folder with PET.nii.gz (SUVbw, g/mL) and CT.nii.gz (HU).
    Returns:
        (PET image, float32 array of shape (2, z, y, x)).
    """
    pet = sitk.ReadImage(str(scan / "PET.nii.gz"), sitk.sitkFloat32)
    ct = sitk.Resample(sitk.ReadImage(str(scan / "CT.nii.gz"), sitk.sitkFloat32), pet, sitk.Transform(),
                       sitk.sitkLinear, -1024.0)  # CT onto the PET grid, as in autoPET training; air outside the FOV
    x = np.stack([sitk.GetArrayFromImage(ct), sitk.GetArrayFromImage(pet)]).astype(np.float32)
    return pet, x


def main() -> None:
    """Load the 5-fold LesionTracer ensemble once and segment every PSMA and FDG scan not yet done."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="DEEP-PSMA root (patient folders)")
    ap.add_argument("--model-dir", required=True, help="extracted LesionTracer weights")
    ap.add_argument("--out-dir", default="drive_sync/preds/deep_psma", help="where predicted masks are written")
    ap.add_argument("--folds", default="0,1,2,3,4", help="ensemble folds")
    ap.add_argument("--mirroring", action="store_true", help="test-time mirroring (8x slower; off in the paper)")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="cpu works but takes hours per scan")
    a = ap.parse_args()

    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    # torch >= 2.6 loads checkpoints with weights_only=True, which rejects numpy scalars in nnU-Net checkpoints (E15)
    torch.serialization.add_safe_globals([np._core.multiarray.scalar, np.dtype] +
                                         [getattr(np.dtypes, n) for n in dir(np.dtypes) if n.endswith("DType")])
    model = next(pathlib.Path(a.model_dir).glob("Dataset*/autoPET3_Trainer*"))
    pr = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=a.mirroring,
                         device=torch.device(a.device), allow_tqdm=False)
    pr.initialize_from_trained_model_folder(str(model), use_folds=tuple(int(f) for f in a.folds.split(",")),
                                            checkpoint_name="checkpoint_final.pth")
    out_dir = pathlib.Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    scans = sorted((p, t) for p in pathlib.Path(a.data_dir).iterdir() if p.is_dir()
                   for t in ("PSMA", "FDG") if (p / t / "PET.nii.gz").exists())
    log.info("model %s, %d scans", model.name, len(scans))
    for patient, tracer in scans:
        out = out_dir / f"{patient.name}_{tracer}.nii.gz"
        if out.exists():  # resumable
            continue
        t0 = time.time()
        try:
            pet, x = load_inputs(patient / tracer)
            # in-process prediction: predict_from_files spawns workers that fail without a __main__ guard (E16)
            pred = np.asarray(pr.predict_single_npy_array(x, {"spacing": list(pet.GetSpacing())[::-1]}, None, None, False))
            mask = sitk.GetImageFromArray(pred.astype(np.uint8)); mask.CopyInformation(pet)
            sitk.WriteImage(mask, str(out))
            log.info("%s %s: %.0f s", patient.name, tracer, time.time() - t0)
        except Exception as e:  # one bad scan must not stop the run
            log.error("%s %s failed: %r", patient.name, tracer, e)


if __name__ == "__main__":
    main()
