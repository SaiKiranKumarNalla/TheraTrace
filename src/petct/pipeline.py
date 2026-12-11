"""Per-study processing used by the streaming run: QC -> lesion features -> radiomics.

One call of ``process_case`` reads the three NIfTI files of a study once, writes
one QC row, one patient-summary row, N lesion rows and radiomics rows (Parquet/CSV
shards on Drive), and returns. Liver reference and organ assignment need
TotalSegmentator and run later on GPU (Phase 2b) from the raw copies on Drive.
"""
from __future__ import annotations

from pathlib import Path  # output paths

import nibabel as nib  # NIfTI reading
import numpy as np  # arrays
import pandas as pd  # tabular outputs

from petct import features  # Vibe-written, Claude-reviewed feature functions
from petct.qc import _classify, qc_case  # QC row + file-role detection
from petct.runlog import get_logger

log = get_logger(__name__, "pipeline")


def _append(df: pd.DataFrame, path: Path) -> None:
    """Append rows to a CSV, writing the header only when the file is new."""
    path.parent.mkdir(parents=True, exist_ok=True)  # derived/ may not exist on first call
    df.to_csv(path, mode="a", header=not path.exists(), index=False)  # append-only, resumable


def process_case(case_id: str, paths: list[Path], cfg: dict, out: Path) -> None:
    """Compute all tables for one study and append them to ``out`` (single-process use)."""
    for name, df in compute_case(case_id, paths, cfg).items():
        _append(df, out / f"{name}.csv")


def compute_case(case_id: str, paths: list[Path], cfg: dict) -> dict[str, pd.DataFrame]:
    """QC one study and, if it passes, extract lesion, summary and radiomics features.

    Pure function (no file writes) so it can run in worker processes; the parent writes
    the returned tables, which avoids concurrent appends to the same CSV.

    Args:
        case_id: autoPET case id (e.g. ``fdg_<hash>_<date>``).
        paths: local CT, PET and mask NIfTI paths for the study.
        cfg: parsed ``configs/data.yaml`` (uses ``qc`` and ``radiomics`` blocks).
    Returns:
        ``{"qc": df, "lesions": df, "patients": df, "radiomics": df}`` (missing keys = nothing to write).
    Raises:
        Exception: any unexpected error propagates so ``stream_batches`` does not
            mark the case done and retries it on the next run.
    """
    row = qc_case(case_id, paths, cfg)  # never raises on bad data
    tables = {"qc": pd.DataFrame([row])}
    if row["status"] != "pass":  # failed studies are recorded in qc.csv only
        log.warning("Case %s failed QC (%s): no features", case_id, row["reasons"])
        return tables
    f = _classify(paths)  # {"ct":..., "pet":..., "label":...}
    pet_img = nib.load(str(f["pet"]))
    pet = pet_img.get_fdata(dtype=np.float32)  # SUVbw g/mL; float32 halves memory vs float64
    mask = nib.load(str(f["label"])).get_fdata(dtype=np.float32) > 0.5  # binary lesion mask
    spacing = tuple(float(s) for s in pet_img.header.get_zooms()[:3])  # mm, numpy axis order

    lesions = features.lesion_table(pet, mask, spacing, case_id)  # one row per connected lesion
    lesions.insert(1, "tracer", row["tracer"])  # tracer column for stratified analyses
    tables["lesions"] = lesions

    summ = {"case_id": case_id, "tracer": row["tracer"], **features.patient_summary(lesions)}
    tables["patients"] = pd.DataFrame([summ])

    labels, _ = features.label_lesions(mask)  # same labelling as lesion_table (26-conn)
    rows = []
    # Radiomics only on the largest lesions (cost bound), ids follow lesion_table's volume order
    for _, les in lesions.head(int(cfg["radiomics"]["max_lesions_per_case"])).iterrows():
        cz = np.round(np.array([les.centroid_x_mm, les.centroid_y_mm, les.centroid_z_mm]) / spacing).astype(int)
        lab = labels[tuple(cz)] if labels[tuple(cz)] else _largest_overlap_label(labels, les, spacing)
        rad = features.radiomics_features(pet, labels == lab, spacing, cfg)  # {} if < min_volume_ml
        if rad:
            rows.append({"case_id": case_id, "lesion_id": int(les.lesion_id), **rad})
    if rows:
        tables["radiomics"] = pd.DataFrame(rows)
    log.info("Case %s: %d lesions, %d with radiomics", case_id, len(lesions), len(rows))
    return tables


def _largest_overlap_label(labels: np.ndarray, les: pd.Series, spacing: tuple) -> int:
    """Find the component label for a lesion whose centroid falls outside it (e.g. C-shaped).

    Matches on voxel count: the component with ``n_voxels`` equal to the lesion row.
    """
    ids, counts = np.unique(labels[labels > 0], return_counts=True)  # component sizes
    match = ids[counts == int(les.n_voxels)]  # same size -> same component
    return int(match[0])  # sizes collide only for identical tiny lesions; radiomics skips those (<1 mL)
