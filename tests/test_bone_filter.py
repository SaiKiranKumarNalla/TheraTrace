"""Claims for scripts/evaluation/bone_fp_filter.py on tiny synthetic arrays (no network, no raw imaging):
bone label ids come from the json by name; the component filter removes only small/low-grade
bone-only components, never PSMA-overlapping ones, and uses 26-connectivity."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "evaluation"))  # scripts are importable modules for testing
sys.path.insert(0, str(REPO / "src"))
import bone_fp_filter as bff  # noqa: E402  (imports discordance_local -> SimpleITK/remotezip, both in requirements)

VOXEL_ML = 0.027  # 3 mm isotropic voxels -> 27 mm^3 = 0.027 mL
LIVER_SUVMEAN = 2.0  # SUVbw g/mL -> low-grade threshold 2 x 2.0 = 4.0


def test_bone_label_ids_derived_from_json_by_name():
    """bone_label_ids on the shipped totseg v2 json returns the 62 bone ids (vertebrae 26-50, ribs 92-115,
    sacrum 25, hips 77-78, femurs 75-76, humerus 69-70, scapula 71-72, clavicula 73-74, sternum 116, skull 91)."""
    labels = json.loads((REPO / "data_meta" / "totseg_v2_total_labels.json").read_text())
    ids = bff.bone_label_ids(labels)
    assert len(ids) == 62
    assert {25, 69, 75, 77, 91, 92, 115, 116} <= ids
    assert 5 not in ids and 117 not in ids  # liver and costal cartilages are not bone


def test_filter_bone_component_rules():
    """On a 16^3 synthetic FDG grid (bone = x < 8, 3 mm voxels): a 27-voxel SUV 3.0 bone component is removed
    (small + low-grade + no PSMA overlap); components are kept when they overlap PSMA, are >= 2 mL with high SUV,
    have high SUV despite being small, have < 80% bone voxels, or lie outside bone. Two diagonally touching voxels
    count as ONE 26-connected component. Input mask is not mutated."""
    shape = (16, 16, 16)
    mask = np.zeros(shape, bool)
    pet = np.ones(shape, float)  # background SUV 1.0
    bone = np.zeros(shape, bool)
    bone[:8] = True  # x < 8 is bone
    psma = np.zeros(shape, bool)
    mask[1:4, 1:4, 1:4] = True; pet[1:4, 1:4, 1:4] = 3.0  # A: small (0.729 mL), low-grade -> removed
    mask[1:4, 6:9, 6:9] = True; pet[1:4, 6:9, 6:9] = 3.0  # B: same but PSMA-overlapping -> kept
    psma[1:4, 6:9, 6:9] = True
    mask[1:7, 10:16, 10:16] = True; pet[1:7, 10:16, 10:16] = 10.0  # D: 5.8 mL in bone, high SUV -> kept
    mask[1:4, 10:13, 1:4] = True; pet[1:4, 10:13, 1:4] = 9.0  # E: small bone but SUV 9 >= 4 -> kept
    mask[7:9, 5:7, 5:7] = True; pet[7:9, 5:7, 5:7] = 1.0  # F: only 4/8 voxels in bone -> kept
    mask[10:13, 1:4, 10:13] = True; pet[10:13, 1:4, 10:13] = 1.0  # C: outside bone -> kept
    mask[5, 1, 1] = True; mask[6, 2, 2] = True; pet[5, 1, 1] = 1.5; pet[6, 2, 2] = 1.5  # G: diagonal pair, one 26-conn component
    orig = mask.copy()
    filtered, removed, info = bff.filter_bone_components(mask, pet, bone, psma, VOXEL_ML, LIVER_SUVMEAN)
    assert info["n_removed"] == 2  # A and the merged diagonal pair G; B/D/E/F/C kept
    assert info["removed_ml"] == pytest.approx((27 + 2) * VOXEL_ML)  # mL from voxel count
    assert removed[1:4, 1:4, 1:4].all() and removed[5, 1, 1] and removed[6, 2, 2]
    assert not removed[1:4, 6:9, 6:9].any()  # PSMA overlap protects B
    assert filtered[1:4, 6:9, 6:9].all() and filtered[1:7, 10:16, 10:16].all()
    assert filtered[1:4, 10:13, 1:4].all() and filtered[7:9, 5:7, 5:7].all() and filtered[10:13, 1:4, 10:13].all()
    assert not filtered[1:4, 1:4, 1:4].any()
    assert np.array_equal(mask, orig)  # pure function: input mask untouched


def test_psma_overlap_always_protects():
    """A bone-only, small, low-grade component that overlaps the PSMA mask is never removed (n_removed == 0),
    because PSMA-concordant disease must survive the filter."""
    shape = (8, 8, 8)
    mask = np.zeros(shape, bool)
    pet = np.ones(shape, float)
    bone = np.ones(shape, bool)  # everything is bone
    psma = np.zeros(shape, bool)
    mask[2:5, 2:5, 2:5] = True
    pet[2:5, 2:5, 2:5] = 2.0  # below 2 x liver (liver 2.0 -> threshold 4.0), 0.729 mL < 2 mL
    psma[3, 3, 3] = True  # single overlapping voxel is enough
    filtered, removed, info = bff.filter_bone_components(mask, pet, bone, psma, VOXEL_ML, LIVER_SUVMEAN)
    assert info["n_removed"] == 0 and info["removed_ml"] == 0.0
    assert filtered[2:5, 2:5, 2:5].all() and not removed.any()
