"""Tests for petct.qc using synthetic 8x8x8 NIfTI cases written to tmp_path (AGENTS.md rule 6)."""
from __future__ import annotations

import numpy as np  # synthetic voxel arrays
import pandas as pd  # read back the appended CSV
import pytest  # approx comparisons

from conftest import write_case  # synthetic-case writer shared with test_split
from petct.qc import append_qc_row, qc_case  # module under test


def _pet(value: float = 2.0) -> np.ndarray:
    """Uniform 8x8x8 PET in SUVbw g/mL -- a plausible body background."""
    return np.full((8, 8, 8), value, dtype=np.float32)


def _mask(lesions: list[tuple[int, int, int]]) -> np.ndarray:
    """8x8x8 mask with label 1 at the given lesion voxels (0 elsewhere)."""
    m = np.zeros((8, 8, 8), dtype=np.uint8)
    for ijk in lesions:
        m[ijk] = 1
    return m


# Lesion voxels far apart in every axis, so 26-connectivity sees 3 separate components
_SEPARATED = [(0, 0, 0), (4, 4, 4), (7, 7, 7)]


def test_passing_case_passes_all_checks(tmp_path, cfg):
    """Claim: a well-formed case (aligned grids, plausible SUV, binary mask) gets status 'pass', empty reasons, and correct stats/tracer/shapes."""
    pet = _pet()
    pet[2, 2, 2] = 5.0  # one hot voxel; keeps suv_max plausible (< 100)
    pet[3, 3, 3] = 4.0
    mask = _mask(_SEPARATED)
    paths = write_case(tmp_path, "FDG_0001", pet, mask)
    row = qc_case("FDG_0001", paths, cfg)
    assert row["status"] == "pass"
    assert row["reasons"] == ""
    assert row["tracer"] == "fdg"  # prefix of the case id, lowercased
    assert row["shape_pet"] == row["shape_ct"] == row["shape_mask"] == "8*8*8"
    assert row["spacing_pet"] == "2*2*2"  # 2 mm written into the affine
    assert row["same_grid"] is True
    assert row["suv_min"] == pytest.approx(2.0)
    assert row["suv_max"] == pytest.approx(5.0)
    assert row["suv_p99"] == pytest.approx(2.0)  # 99th percentile of a mostly-uniform volume
    assert row["mask_labels"] == "0,1"
    assert row["n_lesion_voxels"] == 3
    assert row["n_components"] == 3  # scipy present in .venv, 26-connectivity


def test_grid_mismatch_on_spacing_fails(tmp_path, cfg):
    """Claim: CT spacing differing from PET beyond qc.spacing_tol_mm sets same_grid False and fails with reason 'grid_mismatch'."""
    paths = write_case(tmp_path, "PSMA_0002", _pet(), _mask([(0, 0, 0)]), ct_spacing=(3.0, 3.0, 3.0))
    row = qc_case("PSMA_0002", paths, cfg)
    assert row["same_grid"] is False
    assert row["status"] == "fail"
    assert "grid_mismatch" in row["reasons"].split(";")
    assert row["tracer"] == "psma"
    assert row["spacing_pet"] == "2*2*2"  # PET spacing is still reported


def test_grid_mismatch_on_affine_fails(tmp_path, cfg):
    """Claim: equal shapes and spacing but a shifted CT affine (not allclose atol 1e-3) still fails as 'grid_mismatch'."""
    paths = write_case(tmp_path, "FDG_0003", _pet(), _mask([(0, 0, 0)]), ct_shift=(1.0, 0.0, 0.0))
    row = qc_case("FDG_0003", paths, cfg)
    assert row["same_grid"] is False
    assert "grid_mismatch" in row["reasons"].split(";")


def test_suv_too_high_fails(tmp_path, cfg):
    """Claim: an SUVbw max above qc.suv_max_plausible (1000 g/mL, E11) fails with reason 'suv_too_high' (likely unit error)."""
    pet = _pet()
    pet[0, 0, 0] = 1500.0
    paths = write_case(tmp_path, "FDG_0004", pet, _mask([(0, 0, 0)]))
    row = qc_case("FDG_0004", paths, cfg)
    assert row["suv_max"] == pytest.approx(1500.0)
    assert row["status"] == "fail"
    assert "suv_too_high" in row["reasons"].split(";")


def test_suv_too_low_fails(tmp_path, cfg):
    """Claim: an SUVbw min below qc.suv_min_plausible (-0.5 g/mL) fails with reason 'suv_too_low'."""
    pet = _pet()
    pet[0, 0, 0] = -2.0
    paths = write_case(tmp_path, "FDG_0005", pet, _mask([(0, 0, 0)]))
    row = qc_case("FDG_0005", paths, cfg)
    assert row["suv_min"] == pytest.approx(-2.0)
    assert "suv_too_low" in row["reasons"].split(";")


def test_non_binary_mask_fails(tmp_path, cfg):
    """Claim: mask labels outside {0,1} fail with reason 'mask_not_binary' and are all listed in mask_labels."""
    mask = _mask([(0, 0, 0)])
    mask[1, 1, 1] = 2  # second label -> not binary
    paths = write_case(tmp_path, "PSMA_0006", _pet(), mask)
    row = qc_case("PSMA_0006", paths, cfg)
    assert row["mask_labels"] == "0,1,2"
    assert row["status"] == "fail"
    assert "mask_not_binary" in row["reasons"].split(";")


def test_missing_file_fails_without_raising(tmp_path, cfg):
    """Claim: a case whose label file is absent returns status 'fail' with reason 'missing_file' instead of raising."""
    paths = write_case(tmp_path, "FDG_0007", _pet(), _mask([(0, 0, 0)]), include=("ct", "pet"))
    row = qc_case("FDG_0007", paths, cfg)
    assert row["status"] == "fail"
    assert row["reasons"] == "missing_file"
    assert row["same_grid"] is False


def test_lesion_volume_ml_correct_at_2mm_spacing(tmp_path, cfg):
    """Claim: at 2 mm isotropic spacing each voxel is 8 mm^3, so lesion_volume_ml == n_lesion_voxels * 8 / 1000 (0.04 mL for 5 voxels)."""
    lesions = [(0, 0, 0), (0, 0, 1), (4, 4, 4), (7, 7, 7), (2, 6, 3)]
    paths = write_case(tmp_path, "FDG_0008", _pet(), _mask(lesions), spacing=(2.0, 2.0, 2.0))
    row = qc_case("FDG_0008", paths, cfg)
    assert row["n_lesion_voxels"] == 5
    assert row["lesion_volume_ml"] == pytest.approx(5 * 2.0 * 2.0 * 2.0 / 1000.0)  # mm^3 -> mL
    assert row["lesion_volume_ml"] == pytest.approx(0.04)


def test_unknown_tracer_for_unrecognised_prefix(tmp_path, cfg):
    """Claim: a case id whose prefix is neither fdg nor psma gets tracer 'unknown'."""
    paths = write_case(tmp_path, "mystery_0001", _pet(), _mask([(0, 0, 0)]))
    row = qc_case("mystery_0001", paths, cfg)
    assert row["tracer"] == "unknown"
    assert row["status"] == "pass"  # tracer is informational, not a QC failure


def test_append_qc_row_writes_header_once(tmp_path, cfg):
    """Claim: append_qc_row creates the CSV with a single header line on first call and appends further rows without repeating it."""
    paths = write_case(tmp_path, "FDG_0009", _pet(), _mask([(0, 0, 0)]))
    row = qc_case("FDG_0009", paths, cfg)
    csv_path = tmp_path / "qc.csv"
    append_qc_row(row, csv_path)
    append_qc_row(row, csv_path)
    lines = csv_path.read_text().strip().splitlines()
    assert len(lines) == 3  # 1 header + 2 data rows
    assert lines[0].startswith("case_id,")  # header comes from the row keys
    df = pd.read_csv(csv_path)
    assert len(df) == 2
    assert df.loc[0, "case_id"] == "FDG_0009"
    assert df.loc[0, "status"] == "pass"


def test_bladder_like_suv_passes(tmp_path, cfg):
    """Claim (E11): an SUVbw max of 300 (FDG urinary bladder) is plausible and passes QC."""
    pet = np.ones((8, 8, 8), np.float32); pet[0, 0, 0] = 300.0
    mask = np.zeros_like(pet); mask[3:5, 3:5, 3:5] = 1
    row = qc_case("FDG_x_1", write_case(tmp_path, "FDG_x_1", pet, mask), cfg)
    assert row["status"] == "pass"
