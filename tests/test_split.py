"""Tests for petct.split, driven by a synthetic QC CSV produced by real qc_case runs."""
from __future__ import annotations

from pathlib import Path

import numpy as np  # synthetic voxel arrays
import pandas as pd  # frame comparison

from conftest import write_case  # synthetic-case writer shared with test_qc
from petct.qc import append_qc_row, qc_case  # build a real QC table end to end
from petct.split import make_split, patient_id  # module under test


def _build_qc_csv(tmp_path: Path, cfg: dict, n_patients_per_tracer: int = 10,
                  cases_per_patient: int = 2) -> Path:
    """Write synthetic passing cases for both tracers and append their QC rows to one CSV.

    Case ids carry an 8-digit date-like suffix ('..._20240100'), so each patient
    has several studies that patient_id() must group together.
    """
    csv_path = tmp_path / "qc.csv"
    for tracer in ("FDG", "PSMA"):
        for p in range(n_patients_per_tracer):
            for s in range(cases_per_patient):
                case_id = f"{tracer}_p{p:02d}_2024010{s}"
                pet = np.full((8, 8, 8), 2.0, dtype=np.float32)
                mask = np.zeros((8, 8, 8), dtype=np.uint8)
                mask[0, 0, 0] = 1
                paths = write_case(tmp_path, case_id, pet, mask)
                append_qc_row(qc_case(case_id, paths, cfg), csv_path)
    return csv_path


def test_patient_id_strips_date_or_index_suffix():
    """Claim: patient_id cuts before the last '_' when the remainder is an 8-digit date or digit-only study index, and keeps the whole id otherwise."""
    assert patient_id("FDG_p01_20240115") == "FDG_p01"  # 8-digit date suffix
    assert patient_id("PSMA_0003_01") == "PSMA_0003"  # study index suffix
    assert patient_id("fdg_nosuffix") == "fdg_nosuffix"  # non-numeric suffix stays
    assert patient_id("fdg") == "fdg"  # no underscore at all


def test_no_patient_leakage_across_splits(tmp_path, cfg):
    """Claim: every patient_id appears in exactly one split -- the patient sets of train/val/test are pairwise disjoint."""
    df = make_split(_build_qc_csv(tmp_path, cfg), seed=42)
    by_split = df.groupby("split")["patient_id"].apply(set)
    names = list(by_split.index)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert by_split.iloc[i].isdisjoint(by_split.iloc[j]), \
                f"patient leak between {names[i]} and {names[j]}"
    # each patient lands somewhere exactly once: 20 patients, 40 cases
    assert df["patient_id"].nunique() == 20
    assert len(df) == 40


def test_split_deterministic_for_same_seed(tmp_path, cfg):
    """Claim: the same seed reproduces the identical split frame, and the default seed is 42 (AGENTS.md determinism rule)."""
    csv_path = _build_qc_csv(tmp_path, cfg)
    a = make_split(csv_path, seed=42)
    b = make_split(csv_path, seed=42)
    c = make_split(csv_path)  # default seed must be 42
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(a, c)


def test_stratification_keeps_both_tracers_in_every_split(tmp_path, cfg):
    """Claim: stratifying by tracer puts both 'fdg' and 'psma' cases into each of train, val and test."""
    df = make_split(_build_qc_csv(tmp_path, cfg), seed=42)
    for split in ("train", "val", "test"):
        tracers = set(df.loc[df["split"] == split, "tracer"].unique())
        assert tracers == {"fdg", "psma"}, f"split {split!r} contains tracers {tracers}"


def test_only_pass_rows_are_split(tmp_path, cfg):
    """Claim: QC rows with status != 'pass' are excluded from the split (here: one SUV-too-high case among 8 passing cases)."""
    csv_path = _build_qc_csv(tmp_path, cfg, n_patients_per_tracer=4, cases_per_patient=1)
    pet = np.full((8, 8, 8), 2.0, dtype=np.float32)
    pet[0, 0, 0] = 1500.0  # above suv_max_plausible (1000, E11) -> QC fail
    mask = np.zeros((8, 8, 8), dtype=np.uint8)
    mask[0, 0, 0] = 1
    paths = write_case(tmp_path, "FDG_bad_20240101", pet, mask)
    append_qc_row(qc_case("FDG_bad_20240101", paths, cfg), csv_path)
    df = make_split(csv_path, seed=42)
    assert "FDG_bad_20240101" not in set(df["case_id"])
    assert len(df) == 8  # only the 8 passing cases (4 fdg + 4 psma)


def test_fractions_applied_per_tracer(tmp_path, cfg):
    """Claim: with 10 patients per tracer and fractions .7/.15/.15, each tracer contributes floor(10*.7)=7 train, floor(10*.15)=1 val and the remaining 2 test patients (x2 cases each), and the output columns are exactly case_id, patient_id, tracer, split."""
    df = make_split(_build_qc_csv(tmp_path, cfg), seed=42)
    assert list(df.columns) == ["case_id", "patient_id", "tracer", "split"]
    patients_per_split = df.groupby("split")["patient_id"].nunique().to_dict()
    assert patients_per_split == {"train": 14, "val": 2, "test": 4}  # 7/1/2 patients x 2 tracers
    assert len(df) == 40  # 20 patients x 2 cases, none dropped


def test_patient_id_real_autopet_format():
    """Two studies of one autoPET III patient (hyphenated dates) map to the same patient id,
    and distinct PSMA patients stay distinct (regression test for E4)."""
    from petct.split import patient_id
    a = patient_id("fdg_3f5e9d7a2c_05-02-2002-NA-PET-CT Ganzkoerper  primaer mit KM-10445")
    b = patient_id("fdg_3f5e9d7a2c_11-08-2003-NA-PET-CT Ganzkoerper  primaer mit KM-55555")
    assert a == b == "fdg_3f5e9d7a2c"
    assert patient_id("psma_0003") != patient_id("psma_0004")
