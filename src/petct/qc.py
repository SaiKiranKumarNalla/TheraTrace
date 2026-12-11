"""Per-case quality control for autoPET III studies (CT + PET + label mask).

QC decides whether a case is usable for the feature dataset. Every check is
deliberately cheap (affine/header + voxel statistics only, CT voxels are never
materialised) so it can run on a streamed batch before anything is copied to
Drive. Bad data never raises: ``qc_case`` returns ``status="fail"`` with
machine-readable ``reasons`` so the caller can log it in ERRORS.md and skip
the case. Units (AGENTS.md rule 8): PET voxels are SUVbw in g/mL, spacings in
mm, volumes in mL.
"""
from __future__ import annotations

import csv  # stdlib CSV writer for the append-only QC table
import pathlib  # OS-independent paths

import nibabel as nib  # NIfTI loading
import numpy as np  # voxel statistics

from petct.runlog import get_logger

try:  # scipy is optional at runtime: without it n_components is reported as -1
    from scipy import ndimage as _ndimage
except ImportError:  # pragma: no cover - only hit on scipy-less environments
    _ndimage = None

log = get_logger(__name__)

# 26-connectivity = face + edge + corner neighbours, i.e. a 3x3x3 block of ones
_STRUCT26 = np.ones((3, 3, 3), dtype=int)

# Fallbacks mirror configs/data.yaml so a partial cfg dict still behaves sanely
_DEFAULT_QC = {"suv_max_plausible": 100.0, "suv_min_plausible": -0.5, "spacing_tol_mm": 0.01}


def _fmt_triplet(vals) -> str:
    """Format a 3-vector as 'a*b*c' (shapes as ints, spacings in mm, 6 significant digits)."""
    return "*".join(f"{float(v):.6g}" for v in vals)


def _tracer(case_id: str) -> str:
    """Infer the tracer from the case-id prefix: first '_'-token, lowercased, if fdg/psma."""
    head = case_id.split("_", 1)[0].lower()  # prefix before the first underscore
    return head if head in {"fdg", "psma"} else "unknown"


def _classify(paths: list[pathlib.Path]) -> dict[str, pathlib.Path | None]:
    """Sort case files into CT ('*_0000.nii.gz'), PET ('*_0001.nii.gz') and label (rest).

    The labelsTr directory wins over the file-name suffix: a label file is named
    '<case>.nii.gz' and the case id itself may end in '_0001', so name-based
    classification alone would mistake the label for the PET channel.
    """
    out: dict[str, pathlib.Path | None] = {"ct": None, "pet": None, "label": None}
    for p in paths:
        p = pathlib.Path(p)
        if "labelsTr" in p.parts:  # label dir is unambiguous, whatever the case id is
            out["label"] = p
        elif p.name.endswith("_0000.nii.gz"):
            out["ct"] = p
        elif p.name.endswith("_0001.nii.gz"):
            out["pet"] = p
        else:  # any other file is treated as the label
            out["label"] = p
    return out


def qc_case(case_id: str, paths: list[pathlib.Path], cfg: dict) -> dict:
    """Run all QC checks for one study and return a flat, CSV-ready row.

    Args:
        case_id: autoPET case id, e.g. 'FDG_0001' (row key + tracer prefix).
        paths: local NIfTI files of the case in any order: CT ('*_0000.nii.gz'),
            PET ('*_0001.nii.gz') and label ('labelsTr/*.nii.gz').
        cfg: parsed configs/data.yaml; only the 'qc' sub-dict is read
            (suv_max_plausible / suv_min_plausible in SUVbw g/mL,
            spacing_tol_mm in mm); missing keys fall back to data.yaml defaults.
    Returns:
        Flat dict with keys case_id, tracer, shape_pet, shape_ct, shape_mask
        ('x*y*z'), spacing_pet ('a*b*c' mm), same_grid, suv_min, suv_max,
        suv_p99 (SUVbw g/mL), mask_labels ('0,1'), n_lesion_voxels,
        lesion_volume_ml (mL), n_components (26-connectivity, -1 without
        scipy), status ('pass'/'fail'), reasons (';'-joined, empty if pass).
        Never raises for bad input data; bad data yields status 'fail'.
    """
    qc_cfg = {**_DEFAULT_QC, **(cfg or {}).get("qc", {})}  # merge over the yaml defaults
    row: dict = {  # NaN/empty defaults keep even a failed row CSV-serialisable
        "case_id": case_id,
        "tracer": _tracer(case_id),
        "shape_pet": "", "shape_ct": "", "shape_mask": "",
        "spacing_pet": "",
        "same_grid": False,
        "suv_min": float("nan"), "suv_max": float("nan"), "suv_p99": float("nan"),
        "mask_labels": "",
        "n_lesion_voxels": 0,
        "lesion_volume_ml": 0.0,
        "n_components": -1,
        "status": "fail",
        "reasons": "",
    }
    files = _classify(paths)
    missing = [k for k, p in files.items() if p is None or not p.exists()]
    if missing:
        # one reason covers all absent members; logged here for ERRORS.md traceability
        log.warning("Case %s: missing file(s) %s -> fail", case_id, missing)
        row["reasons"] = "missing_file"
        return row

    imgs: dict[str, nib.Nifti1Image] = {}
    for kind, p in files.items():
        try:
            imgs[kind] = nib.load(str(p))  # header/affine available without reading voxels
        except Exception as e:  # noqa: BLE001 - a corrupt NIfTI must not kill the batch
            log.error("Case %s: cannot read %s (%r) -> fail", case_id, p, e)
            row["reasons"] = "missing_file"
            return row

    imgs["mask"] = imgs.pop("label")  # E2 fix: grid checks key the label as "mask"
    pet, ct, mask = imgs["pet"], imgs["ct"], imgs["mask"]
    pet_data = pet.get_fdata()  # SUVbw g/mL as float64
    mask_data = mask.get_fdata()
    # CT voxels are never materialised: shape/affine/zooms suffice for the grid check

    shapes = {"pet": pet.shape, "ct": ct.shape, "mask": mask.shape}
    row["shape_pet"] = _fmt_triplet(shapes["pet"][:3])
    row["shape_ct"] = _fmt_triplet(shapes["ct"][:3])
    row["shape_mask"] = _fmt_triplet(shapes["mask"][:3])

    zooms = {k: np.asarray(img.header.get_zooms()[:3], dtype=float) for k, img in imgs.items()}  # mm
    row["spacing_pet"] = _fmt_triplet(zooms["pet"])
    tol = float(qc_cfg["spacing_tol_mm"])  # mm
    pairs = [("pet", "ct"), ("pet", "mask"), ("ct", "mask")]  # all three must agree pairwise
    shapes_equal = shapes["pet"] == shapes["ct"] == shapes["mask"]
    spacing_ok = all(np.allclose(zooms[a], zooms[b], atol=tol, rtol=0) for a, b in pairs)  # rtol=0: pure absolute tol
    affines = {k: img.affine for k, img in imgs.items()}
    affine_ok = all(np.allclose(affines[a], affines[b], atol=1e-3) for a, b in pairs)
    same_grid = bool(shapes_equal and spacing_ok and affine_ok)
    row["same_grid"] = same_grid

    # SUV statistics in SUVbw g/mL; nan-safe so NaN/inf voxels cannot raise,
    # and skipped for a zero-size array (nanmin would raise on empty input)
    if pet_data.size:
        row["suv_min"] = float(np.nanmin(pet_data))
        row["suv_max"] = float(np.nanmax(pet_data))
        row["suv_p99"] = float(np.nanpercentile(pet_data, 99))

    labels = np.unique(mask_data)  # sorted unique mask values
    row["mask_labels"] = ",".join(str(int(v)) if float(v).is_integer() else f"{float(v):g}" for v in labels)
    binary = set(labels.tolist()) <= {0, 1}  # 0.0 == 0 in Python, so float masks still pass
    lesion = mask_data != 0  # any non-background voxel counts as lesion
    n_vox = int(np.count_nonzero(lesion))
    row["n_lesion_voxels"] = n_vox
    voxel_mm3 = float(np.prod(zooms["pet"]))  # the PET grid defines physical voxel size
    row["lesion_volume_ml"] = n_vox * voxel_mm3 / 1000.0  # mm^3 -> mL (AGENTS.md rule 8)

    if _ndimage is not None:  # scipy importable: count 26-connected lesion components
        _, n_comp = _ndimage.label(lesion, structure=_STRUCT26)
        row["n_components"] = int(n_comp)
    # else n_components stays -1 (scipy not importable)

    reasons: list[str] = []
    if not same_grid:
        reasons.append("grid_mismatch")
        log.info("Case %s: grid mismatch shapes=%s spacing_ok=%s affine_ok=%s",
                 case_id, shapes, spacing_ok, affine_ok)
    if row["suv_max"] > float(qc_cfg["suv_max_plausible"]):
        reasons.append("suv_too_high")
    if row["suv_min"] < float(qc_cfg["suv_min_plausible"]):
        reasons.append("suv_too_low")
    if not binary:
        reasons.append("mask_not_binary")
    row["status"] = "fail" if reasons else "pass"
    row["reasons"] = ";".join(reasons)
    if reasons:
        log.warning("Case %s: QC fail (%s)", case_id, row["reasons"])
    else:
        log.info("Case %s: QC pass (lesion %.4f mL, %d component(s))",
                 case_id, row["lesion_volume_ml"], row["n_components"])
    return row


def append_qc_row(row: dict, csv_path: pathlib.Path) -> None:
    """Append one QC row to a CSV file, writing the header first if the file is new.

    Args:
        row: flat dict from ``qc_case``; its key order becomes the CSV column order.
        csv_path: target CSV; parent directories are created if missing.
    Returns:
        None. The row is appended in place; existing files are never rewritten.
    """
    csv_path = pathlib.Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)  # derived/ may not exist yet
    new = not csv_path.exists() or csv_path.stat().st_size == 0  # header only for a fresh file
    with csv_path.open("a", newline="") as f:  # newline="" is required by the csv module
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new:
            writer.writeheader()
        writer.writerow(row)
    log.info("Appended QC row for %s to %s", row.get("case_id"), csv_path)
