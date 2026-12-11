"""Tests for petct.features on small synthetic volumes (AGENTS.md rule 6: no raw data on the Mac).

All arrays are 20x20x20 (or 30x30x30) float volumes at 2 mm isotropic spacing unless
stated otherwise; PET values are SUVbw g/mL, volumes in mL (1 voxel = 8 mm^3 = 0.008 mL).
"""
from __future__ import annotations

import numpy as np  # synthetic voxel arrays
import pytest  # approx comparisons / importorskip

from petct.features import (_RADIOMICS_CLASSES, assign_organs, label_lesions, lesion_table,
                            liver_reference, patient_summary, radiomics_features, suv_peak_map)

SPACING = (2.0, 2.0, 2.0)  # mm, isotropic test grid


def _vol(shape: tuple[int, int, int] = (20, 20, 20), bg: float = 1.0) -> np.ndarray:
    """Uniform PET volume in SUVbw g/mL with a plausible background value."""
    return np.full(shape, bg, dtype=np.float64)


def _sphere_mask(shape: tuple[int, int, int], centre: tuple[int, int, int],
                 radius_mm: float, spacing=SPACING) -> np.ndarray:
    """Boolean mask of the sphere of radius_mm around centre (voxel index), anisotropy-aware."""
    idx = np.indices(shape).astype(np.float64)  # index grids along axes 0,1,2
    dist_mm = np.sqrt(sum((idx[a] - centre[a]) ** 2 * spacing[a] ** 2 for a in range(3)))
    return dist_mm <= radius_mm


def _cube_mask(shape: tuple[int, int, int], lo: tuple[int, int, int],
               hi: tuple[int, int, int]) -> np.ndarray:
    """Boolean mask of the axis-aligned voxel cube [lo, hi) per axis."""
    m = np.zeros(shape, dtype=bool)
    m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
    return m


def test_two_separated_cubes_give_two_lesions_with_exact_volumes():
    """Claim: two 26-disconnected 3x3x3 cubes yield n=2 components and lesion_table volumes of exactly 27*8/1000 = 0.216 mL each, with lesion_id 1..2 and case_id propagated."""
    pet = _vol()
    pet[2:5, 2:5, 2:5] = 4.0  # cube A: 27 voxels
    pet[12:15, 12:15, 12:15] = 6.0  # cube B: 27 voxels, far away -> separate component
    mask = np.zeros((20, 20, 20), dtype=np.uint8)
    mask[2:5, 2:5, 2:5] = 1
    mask[12:15, 12:15, 12:15] = 1
    labels, n = label_lesions(mask)
    assert n == 2  # 26-connectivity sees the two cubes as separate
    assert set(np.unique(labels)) == {0, 1, 2}
    df = lesion_table(pet, mask, SPACING, "FDG_0001")
    assert len(df) == 2
    assert df["lesion_id"].tolist() == [1, 2]  # ids 1..n in volume order
    assert df["case_id"].tolist() == ["FDG_0001", "FDG_0001"]
    assert df["n_voxels"].tolist() == [27, 27]
    assert df["volume_ml"].tolist() == pytest.approx([0.216, 0.216])  # 27 * 8 mm^3 / 1000
    # equal volumes -> stable sort keeps scan order: the [2:5]^3 cube (SUV 4) is lesion_id 1
    assert df["suv_max"].tolist() == pytest.approx([4.0, 6.0])


def test_lesion_table_sorted_by_volume_descending():
    """Claim: lesion_table sorts rows by volume_ml descending and assigns lesion_id 1 to the largest (27-voxel cube = 0.216 mL before the 8-voxel cube = 0.064 mL)."""
    pet = _vol()
    pet[2:5, 2:5, 2:5] = 4.0  # 27 voxels = 0.216 mL
    pet[16:18, 16:18, 16:18] = 9.0  # 8 voxels = 0.064 mL
    mask = np.zeros((20, 20, 20), dtype=np.uint8)
    mask[2:5, 2:5, 2:5] = 1
    mask[16:18, 16:18, 16:18] = 1
    df = lesion_table(pet, mask, SPACING, "PSMA_0002")
    assert df["lesion_id"].tolist() == [1, 2]
    assert df.loc[0, "volume_ml"] == pytest.approx(0.216)  # largest first
    assert df.loc[1, "volume_ml"] == pytest.approx(0.064)
    assert df.loc[0, "n_voxels"] == 27
    assert df.loc[1, "n_voxels"] == 8
    # centroid of the 3x3x3 cube at [2:5) is index (3,3,3) -> 6 mm per axis at 2 mm spacing
    assert df.loc[0, "centroid_x_mm"] == pytest.approx(6.0)
    assert df.loc[0, "centroid_y_mm"] == pytest.approx(6.0)
    assert df.loc[0, "centroid_z_mm"] == pytest.approx(6.0)
    assert df.loc[0, "bbox_extent_mm_x"] == pytest.approx(6.0)  # 3 voxels * 2 mm


def test_uniform_sphere_suv_peak_equals_suv_max():
    """Claim: for a uniform SUV=5 sphere larger than 1 mL, the 1 mL sphere-mean at interior voxels is exactly 5, so lesion suv_peak == suv_max == 5 within 1e-6."""
    pet = _vol(bg=1.0)
    sphere = _sphere_mask((20, 20, 20), (10, 10, 10), radius_mm=8.0)  # 257 voxels = 2.056 mL > 1 mL
    pet[sphere] = 5.0
    peak = suv_peak_map(pet, SPACING, volume_ml=1.0)
    assert peak[10, 10, 10] == pytest.approx(5.0, abs=1e-6)  # kernel fully inside the lesion
    df = lesion_table(pet, sphere.astype(np.uint8), SPACING, "FDG_0003")
    assert len(df) == 1
    assert df.loc[0, "suv_max"] == pytest.approx(5.0)
    assert df.loc[0, "suv_peak"] == pytest.approx(5.0, abs=1e-6)  # max of sphere means over lesion
    assert df.loc[0, "volume_ml"] == pytest.approx(257 * 8 / 1000)


def test_hot_voxel_suv_peak_well_below_suv_max():
    """Claim: a single SUV=20 voxel in SUV=1 background keeps suv_max=20 but the 1 mL sphere-mean (123 voxels at 2 mm) smooths it to 142/123 ~ 1.154, well below 20."""
    pet = _vol(bg=1.0)
    pet[10, 10, 10] = 20.0
    mask = np.zeros((20, 20, 20), dtype=np.uint8)
    mask[10, 10, 10] = 1
    peak = suv_peak_map(pet, SPACING)
    assert peak[10, 10, 10] == pytest.approx(142.0 / 123.0, rel=1e-9)  # (122*1 + 20)/123
    df = lesion_table(pet, mask, SPACING, "FDG_0004")
    assert df.loc[0, "suv_max"] == pytest.approx(20.0)
    assert df.loc[0, "suv_peak"] == pytest.approx(142.0 / 123.0, rel=1e-6)
    assert df.loc[0, "suv_peak"] < 5.0  # peak smooths the hot voxel far below 20


def test_suv_peak_map_respects_spacing():
    """Claim: the spherical kernel is anisotropy-aware -- the same hot voxel gives a 1 mL sphere-mean of 142/123 at 2 mm spacing but exactly 2.0 at 4 mm spacing (only 19 voxels fit in 1 mL)."""
    pet = _vol(bg=1.0)
    pet[10, 10, 10] = 20.0
    peak_2mm = suv_peak_map(pet, (2.0, 2.0, 2.0))[10, 10, 10]
    peak_4mm = suv_peak_map(pet, (4.0, 4.0, 4.0))[10, 10, 10]
    assert peak_2mm == pytest.approx(142.0 / 123.0, rel=1e-9)
    assert peak_4mm == pytest.approx(2.0, rel=1e-9)  # (18*1 + 20)/19
    assert peak_4mm > peak_2mm  # coarser grid -> fewer voxels in the sphere -> less smoothing


def test_tlg_equals_suv_mean_times_volume():
    """Claim: tlg == suv_mean * volume_ml for a non-uniform lesion (125-voxel cube with a gradient, volume exactly 1.0 mL at 2 mm spacing)."""
    pet = _vol(bg=1.0)
    pet[2:7, 2:7, 2:7] = np.linspace(2.0, 6.0, 125).reshape(5, 5, 5)  # non-uniform SUV
    mask = _cube_mask((20, 20, 20), (2, 2, 2), (7, 7, 7)).astype(np.uint8)
    df = lesion_table(pet, mask, SPACING, "FDG_0005")
    row = df.loc[0]
    assert row["volume_ml"] == pytest.approx(1.0)  # 125 voxels * 8 mm^3 = 1000 mm^3 = 1 mL
    assert row["suv_mean"] == pytest.approx(4.0)  # linspace(2,6,125) has mean 4
    assert row["tlg"] == pytest.approx(row["suv_mean"] * row["volume_ml"])
    assert row["tlg"] == pytest.approx(4.0)


def test_dmax_is_centroid_distance_and_zero_for_one_lesion():
    """Claim: dmax_mm equals the max Euclidean distance between lesion centroids in mm (cubes at centroids 6/23/33 mm -> 27*sqrt(3) between the outer two), dmax_bulk_mm is measured from the largest lesion only (17*sqrt(3)), and both are 0.0 for a single lesion."""
    pet = _vol(bg=1.0)
    pet[2:5, 2:5, 2:5] = 5.0  # A: 27 vox, centroid idx (3,3,3) -> (6,6,6) mm
    pet[10:14, 10:14, 10:14] = 5.0  # B: 64 vox (largest), centroid idx (11.5,)*3 -> (23,23,23) mm
    pet[16:18, 16:18, 16:18] = 5.0  # C: 8 vox, centroid idx (16.5,)*3 -> (33,33,33) mm
    mask = np.zeros((20, 20, 20), dtype=np.uint8)
    mask[2:5, 2:5, 2:5] = 1
    mask[10:14, 10:14, 10:14] = 1
    mask[16:18, 16:18, 16:18] = 1
    df = lesion_table(pet, mask, SPACING, "FDG_0006")
    s = patient_summary(df)
    assert s["n_lesions"] == 3
    assert s["mtv_ml"] == pytest.approx((27 + 64 + 8) * 8 / 1000)  # 0.792 mL
    assert s["largest_lesion_ml"] == pytest.approx(64 * 8 / 1000)  # 0.512 mL
    assert s["suv_max"] == pytest.approx(5.0)
    assert s["tlg_total"] == pytest.approx(df["tlg"].sum())
    assert s["dmax_mm"] == pytest.approx(27.0 * np.sqrt(3.0))  # A-C: 27 mm per axis
    assert s["dmax_bulk_mm"] == pytest.approx(17.0 * np.sqrt(3.0))  # B(largest)-A
    # single lesion: no inter-lesion distance -> dmax and dmax_bulk are 0
    mask1 = _cube_mask((20, 20, 20), (2, 2, 2), (5, 5, 5)).astype(np.uint8)  # cube A only
    df1 = lesion_table(pet, mask1, SPACING, "FDG_0006")
    s1 = patient_summary(df1)
    assert s1["n_lesions"] == 1
    assert s1["dmax_mm"] == 0.0
    assert s1["dmax_bulk_mm"] == 0.0


def test_patient_summary_empty_table():
    """Claim: patient_summary of an empty lesion table returns n_lesions 0, zero sums/distances and NaN SUV maxima instead of raising."""
    pet = _vol()
    df = lesion_table(pet, np.zeros((20, 20, 20), dtype=np.uint8), SPACING, "FDG_0007")
    assert len(df) == 0
    s = patient_summary(df)
    assert s["n_lesions"] == 0
    assert s["mtv_ml"] == 0.0 and s["tlg_total"] == 0.0 and s["largest_lesion_ml"] == 0.0
    assert s["dmax_mm"] == 0.0 and s["dmax_bulk_mm"] == 0.0
    assert np.isnan(s["suv_max"]) and np.isnan(s["suv_peak_max"])


def test_liver_reference_uniform_and_empty_after_erosion():
    """Claim: on a uniform SUV=2 liver, liver_reference gives mean 2.0, sd 0.0, percist_threshold = 1.5*2+2*0 = 3.0 with 1000 voxels left after 10 mm erosion of a 20^3 mask at 2 mm; a 4^3 liver mask erodes to empty -> NaN reference with liver_voxels 0."""
    pet = _vol(bg=2.0)
    liver = np.ones((20, 20, 20), dtype=np.uint8)  # whole FOV is liver
    ref = liver_reference(pet, liver, SPACING, erode_mm=10.0)
    assert ref["liver_suv_mean"] == pytest.approx(2.0)
    assert ref["liver_suv_sd"] == pytest.approx(0.0)
    assert ref["percist_threshold"] == pytest.approx(3.0)  # 1.5*mean + 2*sd
    assert ref["liver_voxels"] == 1000  # 10 mm = 5 voxels eroded per side -> [5:15]^3
    small = np.zeros((20, 20, 20), dtype=np.uint8)
    small[8:12, 8:12, 8:12] = 1  # 4^3 block: a 10 mm ball cannot fit -> empty after erosion
    ref_empty = liver_reference(pet, small, SPACING, erode_mm=10.0)
    assert ref_empty["liver_voxels"] == 0
    assert np.isnan(ref_empty["liver_suv_mean"])
    assert np.isnan(ref_empty["liver_suv_sd"])
    assert np.isnan(ref_empty["percist_threshold"])


def test_assign_organs_overlap_dilation_and_other_soft_tissue():
    """Claim: assign_organs maps each lesion to its largest-overlap organ ({1:liver, 2:lung, 5:liver by 18 vs 9 voxels}), falls back to <=3-voxel dilation when there is no direct overlap ({3:spleen after 1 dilation}), and returns 'other_soft_tissue' when no organ is within 3 voxels ({4})."""
    shape = (30, 30, 30)
    organ_seg = np.zeros(shape, dtype=np.int32)
    organ_seg[2:8, 2:8, 2:8] = 1  # liver
    organ_seg[20:26, 20:26, 20:26] = 2  # lung
    organ_seg[8:11, 2:8, 2:8] = 3  # spleen next to the liver
    names = {1: "liver", 2: "lung", 3: "spleen"}
    lesion_labels = np.zeros(shape, dtype=np.int32)
    lesion_labels[3:5, 3:5, 3:5] = 1  # inside liver -> direct overlap
    lesion_labels[21:24, 21:24, 21:24] = 2  # inside lung -> direct overlap
    lesion_labels[8:10, 8:10, 8:10] = 3  # no organ overlap; 1 dilation reaches spleen/liver -> spleen (3 vs 1 voxels)
    lesion_labels[13:15, 13:15, 13:15] = 4  # >3 voxels from every organ -> other_soft_tissue
    lesion_labels[6:9, 3:6, 3:6] = 5  # overlaps liver (18 vox) and spleen (9 vox) -> liver wins
    out = assign_organs(lesion_labels, organ_seg, names)
    assert out == {1: "liver", 2: "lung", 3: "spleen", 4: "other_soft_tissue", 5: "liver"}


def test_radiomics_firstorder_maximum_and_min_volume(cfg):
    """Claim: radiomics_features on a uniform SUV=8 lesion of ~2 mL returns a non-empty dict without diagnostics_ keys whose original_firstorder_Maximum is close to the max SUV (8.0) and which contains at least one original_<class>_ key for EACH of the seven enabled IBSI classes in _RADIOMICS_CLASSES, and returns {} for a lesion below radiomics.min_volume_ml (single voxel = 0.008 mL < 1.0). Skipped if pyradiomics is not importable."""
    pytest.importorskip("radiomics")  # texture test only where pyradiomics is installed
    pet = _vol(bg=1.0)
    lesion = _sphere_mask((20, 20, 20), (10, 10, 10), radius_mm=7.8)  # 251 voxels = 2.008 mL >= 1.0
    pet[lesion] = 8.0
    feats = radiomics_features(pet, lesion.astype(np.uint8), SPACING, cfg)
    assert len(feats) > 10  # firstorder + shape + all 5 texture classes
    assert not any(k.startswith("diagnostics_") for k in feats)
    assert "original_firstorder_Maximum" in feats
    assert feats["original_firstorder_Maximum"] == pytest.approx(8.0, abs=1e-3)
    for cls in _RADIOMICS_CLASSES:  # every enabled IBSI class contributes at least one feature
        assert any(k.startswith(f"original_{cls}_") for k in feats), f"no original_{cls}_* key"
    tiny = np.zeros((20, 20, 20), dtype=np.uint8)
    tiny[10, 10, 10] = 1  # 0.008 mL < min_volume_ml 1.0 -> texture unstable, skip
    assert radiomics_features(pet, tiny, SPACING, cfg) == {}


def test_radiomics_classes_are_the_full_ibsi_set():
    """Claim: _RADIOMICS_CLASSES is exactly the seven IBSI classes {firstorder, shape, glcm, glrlm, glszm, gldm, ngtdm} -- ALL texture classes enabled -- and the radiomics_features docstring names each of them, so the stdmask Kaggle kernel (build_kernel.py concatenates features.py) extracts the full set unchanged."""
    assert len(_RADIOMICS_CLASSES) == 7
    assert set(_RADIOMICS_CLASSES) == {"firstorder", "shape", "glcm", "glrlm", "glszm", "gldm", "ngtdm"}
    doc = radiomics_features.__doc__ or ""
    for cls in _RADIOMICS_CLASSES:  # the docstring must list the class it enables
        assert cls in doc


def test_cropped_lesion_table_matches_full_volume():
    """Bounding-box cropping (speed-up) gives the same suv_peak, suv_max and mm centroids as a full-volume computation."""
    import numpy as np
    from petct import features
    rng = np.random.default_rng(0)
    pet = rng.random((60, 50, 40)).astype(np.float32) * 5
    mask = np.zeros(pet.shape, bool); mask[30:36, 20:27, 10:14] = True; mask[5:8, 40:44, 30:33] = True
    sp = (2.0, 2.5, 3.0)
    t = features.lesion_table(pet, mask, sp, "c")
    labels, _ = features.label_lesions(mask); peak = features.suv_peak_map(pet, sp)
    for _, r in t.iterrows():
        idx = np.round(np.array([r.centroid_x_mm, r.centroid_y_mm, r.centroid_z_mm]) / sp).astype(int)
        v = labels == labels[tuple(idx)]
        assert abs(r.suv_peak - peak[v].max()) < 1e-5 and abs(r.suv_max - pet[v].max()) < 1e-5
