"""Tests for petct.stdmask and the Kaggle kernel builder (AGENTS.md rule 6: synthetic arrays only).

petct.stdmask: the EANM 41%-of-SUVmax rule on a lesion with a cold rim, the
largest-component/SUVmax-voxel rule, exact erode/dilate voxel counts of a
5x5x5 cube under the 6-connected cross, the erosion floor, dilate+restrict, and
ICC(3,1) (identical columns, seeded noise, a hand-computed 2x2 matrix, the
Shrout & Fleiss 1979 reference, NaN-row dropping). build_kernel: the produced
single-file kernel must py_compile and carry the right metadata.
"""
from __future__ import annotations

import json  # read kernel-metadata.json
import py_compile  # the built kernel must compile
import sys  # make scripts/radiomics importable
from pathlib import Path  # repo root / tmp paths

import numpy as np  # synthetic voxel arrays
import pytest  # approx

from petct.stdmask import icc_3_1, perturb_mask, standardise_mask

REPO_ROOT = Path(__file__).resolve().parents[1]  # tests/ sits one level below the repo root
sys.path.insert(0, str(REPO_ROOT / "scripts" / "radiomics"))  # build_kernel lives there
import build_kernel  # noqa: E402  (path inserted above)

# 6 targets x 4 raters from the Shrout & Fleiss (1979) worked example;
# hand-computed two-way ANOVA: MS_R = 11.2417, MS_E = 1.0194 -> ICC(3,1) = 0.7148
SHROUT_FLEISS_1979 = np.array([
    [9, 2, 5, 8],
    [6, 1, 3, 2],
    [8, 4, 6, 8],
    [7, 1, 2, 6],
    [10, 5, 6, 9],
    [6, 2, 4, 7],
], dtype=float)


def test_standardise_mask_removes_cold_rim_keeps_core_and_suvmax_voxel():
    """Claim: on a lesion whose expert mask includes a cold rim (SUV 0.5) around a hot core (SUV 10), standardise_mask with frac=0.41 keeps exactly the 64-voxel core (threshold 0.41*10 = 4.1 removes every rim voxel) and the returned mask attains the lesion SUVmax of 10."""
    pet = np.zeros((12, 12, 12), dtype=float)  # SUVbw g/mL background
    core = np.zeros((12, 12, 12), dtype=bool)
    core[4:8, 4:8, 4:8] = True  # 4^3 = 64 voxels, SUV 10
    rim = np.zeros((12, 12, 12), dtype=bool)
    rim[3:9, 3:9, 3:9] = True
    rim[4:8, 4:8, 4:8] = False  # 6^3 - 4^3 = 152 rim voxels, SUV 0.5 (near-zero background, E13)
    pet[core] = 10.0
    pet[rim] = 0.5
    std = standardise_mask(pet, core | rim)  # expert mask = core + cold rim
    assert np.array_equal(std, core)  # rim (SUV 0.5 < 4.1) fully removed, core fully kept
    assert std.sum() == 64
    assert float(pet[std].max()) == 10.0  # SUVmax voxel(s) kept


def test_standardise_mask_keeps_only_component_containing_suvmax_voxel():
    """Claim: when the 41% threshold leaves two disconnected hot islands, only the island containing the lesion SUVmax voxel survives -- a hot satellite elsewhere is dropped (SUVmax 8 in the 64-voxel blob vs SUV 6 in the 27-voxel satellite -> blob kept), and if the satellite holds the SUVmax (9 > 8) the satellite is kept instead."""
    pet = np.zeros((20, 20, 20), dtype=float)
    blob = np.zeros((20, 20, 20), dtype=bool)
    blob[2:6, 2:6, 2:6] = True  # 64 voxels
    sat = np.zeros((20, 20, 20), dtype=bool)
    sat[12:15, 12:15, 12:15] = True  # 27 voxels, disconnected (26-conn) from the blob
    lesion = blob | sat
    pet[blob] = 8.0  # lesion SUVmax = 8 -> threshold 3.28, satellite at 6 also passes
    pet[sat] = 6.0
    std = standardise_mask(pet, lesion)
    assert np.array_equal(std, blob)  # SUVmax voxel is in the blob -> satellite dropped
    pet2 = np.zeros((20, 20, 20), dtype=float)
    pet2[blob] = 8.0
    pet2[sat] = 9.0  # now the SUVmax voxel sits in the smaller satellite
    std2 = standardise_mask(pet2, lesion)
    assert np.array_equal(std2, sat)  # component containing the SUVmax voxel wins, even if smaller


def test_perturb_mask_erode_dilate_exact_counts_on_5x5x5_cube():
    """Claim: on a 5x5x5 cube at [2:7)^3 in a 9^3 volume, 1-voxel erosion with the 6-connected cross leaves exactly the interior [3:6)^3 = 27 voxels, and dilation adds exactly the 6 face layers (6 * 25 = 150) for 125 + 150 = 275 voxels -- edge/corner voxels of the 7^3 shell stay empty because the cross has no diagonal arms."""
    m = np.zeros((9, 9, 9), dtype=bool)
    m[2:7, 2:7, 2:7] = True  # 125 voxels
    er = perturb_mask(m, "erode")
    expected_er = np.zeros((9, 9, 9), dtype=bool)
    expected_er[3:6, 3:6, 3:6] = True  # only voxels whose 6 face neighbours are all inside survive
    assert np.array_equal(er, expected_er)
    assert er.sum() == 27  # 3x3x3
    di = perturb_mask(m, "dilate")
    assert di.sum() == 275  # 125 + 6 face layers of 25
    assert di[1, 4, 4] and di[7, 4, 4]  # one face step along axis 0 in/out
    assert di[4, 1, 4] and di[4, 7, 4] and di[4, 4, 1] and di[4, 4, 7]  # face steps along axes 1, 2
    assert not di[1, 1, 4]  # edge of the 7^3 shell: L1 distance 2 from the cube -> excluded
    assert not di[1, 1, 1]  # corner of the shell: L1 distance 3 -> excluded
    assert di[2:7, 2:7, 2:7].all()  # dilation always contains the original mask


def test_perturb_mask_erosion_floor_returns_original():
    """Claim: eroding a 2x2x2 cube (8 voxels) with the cross leaves 0 voxels, which is below the 10-voxel floor, so perturb_mask returns the original 8-voxel mask unchanged."""
    m = np.zeros((6, 6, 6), dtype=bool)
    m[2:4, 2:4, 2:4] = True  # 8 voxels; no voxel has all 6 face neighbours inside
    out = perturb_mask(m, "erode")
    assert np.array_equal(out, m)  # floor kicked in: original returned, not the empty erosion
    assert out.sum() == 8


def test_perturb_mask_dilate_respects_restrict():
    """Claim: dilating a 3x3x3 cube (27 voxels, spanning [2:7)^3 after dilation = 27 + 6*9 = 81) and ANDing with a restrict mask keeps exactly dilate ∩ restrict: with restrict = cube ∪ {(6,4,4)} the result is the cube plus that single extra voxel (28 voxels)."""
    m = np.zeros((9, 9, 9), dtype=bool)
    m[3:6, 3:6, 3:6] = True  # 27 voxels
    assert perturb_mask(m, "dilate").sum() == 81  # no restrict: full cross dilation, no FOV clipping
    restrict = m.copy()
    restrict[6, 4, 4] = True  # allow exactly one voxel of the +x face layer
    out = perturb_mask(m, "dilate", restrict=restrict)
    expected = m.copy()
    expected[6, 4, 4] = True
    assert np.array_equal(out, expected)
    assert out.sum() == 28


def test_perturb_mask_rejects_unknown_mode():
    """Claim: perturb_mask raises ValueError for a mode other than 'erode'/'dilate'."""
    m = np.zeros((5, 5, 5), dtype=bool)
    m[2, 2, 2] = True
    with pytest.raises(ValueError):
        perturb_mask(m, "shrink")


def test_icc_identical_columns_is_one():
    """Claim: k identical rating columns give MS_E = 0, so ICC(3,1) = 1 exactly."""
    x = np.arange(20.0)
    assert icc_3_1(np.column_stack([x, x, x])) == 1.0


def test_icc_independent_noise_near_zero():
    """Claim: for n=500 subjects x 2 raters of independent standard-normal noise (seed 42, AGENTS.md rule 7), ICC(3,1) lies within ±0.15 of 0 (its sampling SD is ~1/sqrt(500) ≈ 0.045)."""
    rng = np.random.default_rng(42)
    a = rng.normal(size=(500, 2))
    assert abs(icc_3_1(a)) < 0.15


def test_icc_hand_computed_small_example():
    """Claim: on [[1, 2], [3, 3]] the two-way ANOVA gives grand mean 2.25, MS_R = 2.25, MS_E = 0.25, so ICC(3,1) = (2.25 - 0.25) / (2.25 + 1 * 0.25) = 0.8 exactly."""
    assert icc_3_1(np.array([[1.0, 2.0], [3.0, 3.0]])) == pytest.approx(0.8)


def test_icc_shrout_fleiss_reference():
    """Claim: the Shrout & Fleiss (1979) 6-target x 4-rater worked example gives ICC(3,1) = 0.71 to 2 dp (MS_R 11.2417, MS_E 1.0194), matching petct.stats.icc_3_1."""
    assert round(icc_3_1(SHROUT_FLEISS_1979), 2) == 0.71


def test_icc_drops_nan_rows():
    """Claim: rows containing any NaN are dropped, so icc_3_1 of an (n+1, k) array with one NaN row equals icc_3_1 of the remaining n rows."""
    a = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 7.0], [np.nan, 1.0]])
    assert icc_3_1(a) == pytest.approx(icc_3_1(a[:3]))
    assert np.isfinite(icc_3_1(a))


def test_build_kernel_produces_py_compilable_single_file(tmp_path):
    """Claim: build_kernel.build('testuser', tmp_path) writes kernel.py that passes py_compile, contains no 'from petct' import lines (names come from the concatenated sources), starts with the pip install of nibabel/remotezip/SimpleITK and pyradiomics from git, embeds all of runlog/stream/features/stdmask/kernel_main (checked via key defs), and writes kernel-metadata.json with id 'testuser/petct-stdmask-radiomics', code_file 'kernel.py', is_private true, enable_gpu false, enable_internet true."""
    kernel_py, meta_path = build_kernel.build("testuser", tmp_path)
    assert kernel_py == tmp_path / "kernel.py"
    assert meta_path == tmp_path / "kernel-metadata.json"
    py_compile.compile(str(kernel_py), doraise=True)  # same check as `python -m py_compile kernel.py`
    src = kernel_py.read_text()
    assert "from petct" not in src  # imports stripped; concatenated defs provide the names
    assert "git+https://github.com/AIM-Harvard/pyradiomics.git" in src.split("begin src/petct")[0]  # pip prefix
    for needle in ("def get_logger", "def open_hf_autopet", "def radiomics_features",
                   "def standardise_mask", "def perturb_mask", "def icc_3_1", "def process_case"):
        assert needle in src  # every concatenated module made it into the single file
    meta = json.loads(meta_path.read_text())
    assert meta == {
        "id": "testuser/petct-stdmask-radiomics",
        "title": "petct stdmask radiomics",
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
