"""Shared helpers for the petct tests: synthetic NIfTI cases written to tmp_path.

AGENTS.md rule 6: no raw imaging data on the Mac -- every test builds tiny
synthetic arrays in pytest's tmp_path instead of touching real studies.
"""
from __future__ import annotations

from pathlib import Path

import nibabel as nib  # write synthetic NIfTI files
import numpy as np  # synthetic voxel arrays
import pytest  # fixtures
import yaml  # load the shipped config

REPO_ROOT = Path(__file__).resolve().parents[1]  # repo root (tests/ sits one level down)


@pytest.fixture
def cfg() -> dict:
    """Parsed configs/data.yaml, so tests run against the real QC thresholds."""
    return yaml.safe_load((REPO_ROOT / "configs" / "data.yaml").read_text())


def write_case(tmp_path: Path, case_id: str, pet: np.ndarray, mask: np.ndarray,
               ct: np.ndarray | None = None, spacing=(2.0, 2.0, 2.0),
               ct_spacing=(2.0, 2.0, 2.0), ct_shift=(0.0, 0.0, 0.0),
               include=("ct", "pet", "label")) -> list[Path]:
    """Write a synthetic nnU-Net-style case under tmp_path and return its file paths.

    Layout mirrors the autoPET zip: imagesTr/<case>_0000.nii.gz (CT),
    imagesTr/<case>_0001.nii.gz (PET), labelsTr/<case>.nii.gz (label).

    Args:
        tmp_path: pytest tmp_path; the case directory is tmp_path/<case_id>.
        case_id: case id used in the file names.
        pet: PET array in SUVbw g/mL, e.g. shape (8, 8, 8).
        mask: label array (0 background, 1 lesion).
        ct: CT array; defaults to zeros with the PET shape.
        spacing: PET/mask voxel size in mm (scalar or 3-tuple).
        ct_spacing: CT voxel size in mm; differing from `spacing` breaks the grid check.
        ct_shift: translation added to the CT affine in mm; breaks the affine check.
        include: which of 'ct', 'pet', 'label' to actually write; omitting one
            simulates a missing file.
    Returns:
        List of written paths in ('ct', 'pet', 'label') order.
    """
    root = tmp_path / case_id
    images = root / "imagesTr"
    labels = root / "labelsTr"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    sp = tuple(spacing) if isinstance(spacing, (tuple, list)) else (float(spacing),) * 3
    ct_sp = tuple(ct_spacing) if isinstance(ct_spacing, (tuple, list)) else (float(ct_spacing),) * 3
    paths: list[Path] = []
    if "ct" in include:
        ct_arr = np.zeros(pet.shape, dtype=np.float32) if ct is None else ct
        aff = np.diag([*ct_sp, 1.0]).astype(float)  # diagonal affine fixes the header zooms
        aff[:3, 3] = ct_shift  # translation makes the CT affine differ from PET
        p = images / f"{case_id}_0000.nii.gz"
        nib.save(nib.Nifti1Image(ct_arr, aff), str(p))
        paths.append(p)
    if "pet" in include:
        aff = np.diag([*sp, 1.0]).astype(float)
        p = images / f"{case_id}_0001.nii.gz"
        nib.save(nib.Nifti1Image(np.asarray(pet, dtype=np.float32), aff), str(p))
        paths.append(p)
    if "label" in include:
        aff = np.diag([*sp, 1.0]).astype(float)  # mask lives on the PET grid
        p = labels / f"{case_id}.nii.gz"
        nib.save(nib.Nifti1Image(np.asarray(mask, dtype=np.uint8), aff), str(p))
        paths.append(p)
    return paths
