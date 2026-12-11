"""Tests for petct.anatomy on synthetic volumes (AGENTS.md rule 6). SUVbw, mL, mm. Each docstring states its claim."""
from __future__ import annotations

import numpy as np

from petct.anatomy import fdg_lesions, organ_of, psma_lesions, render_mip

SP = (4.0, 4.0, 4.0)  # mm; 64 mm^3 = 0.064 mL per voxel
NAMES = {5: "liver", 30: "vertebrae_L3"}


def _vol():
    """32^3 PET with two lesions: hot (SUV 25, 3x3x3 in L3) and cool (SUV 6, 3x3x3 in liver)."""
    pet = np.ones((32, 32, 32), np.float32)
    org = np.zeros((32, 32, 32), np.int32)
    mask = np.zeros((32, 32, 32), bool)
    mask[4:7, 4:7, 4:7] = True; pet[4:7, 4:7, 4:7] = 25; org[3:8, 3:8, 3:8] = 30
    mask[20:23, 20:23, 20:23] = True; pet[20:23, 20:23, 20:23] = 6; org[15:28, 15:28, 15:28] = 5
    return pet, org, mask


def test_organ_majority_and_shell_fallback():
    """A lesion inside an organ gets that organ; one beside it gets it via the shell; one far away is soft_tissue."""
    _, org, _ = _vol()
    inside = np.zeros_like(org, bool); inside[5, 5, 5] = True
    beside = np.zeros_like(org, bool); beside[9, 5, 5] = True  # 2 voxels outside the L3 box
    far = np.zeros_like(org, bool); far[0, 31, 0] = True
    assert organ_of(inside, org, NAMES) == "vertebrae_L3"
    assert organ_of(beside, org, NAMES) == "vertebrae_L3"
    assert organ_of(far, org, NAMES) == "soft_tissue"


def test_psma_ids_and_criterion_flags():
    """P1 is the hottest lesion (L3, bone, meets criteria); P2 (SUV 6, liver) is flagged below 10 and below liver 7."""
    pet, org, mask = _vol()
    rows, ids = psma_lesions(mask, pet, org, NAMES, SP, liver_suvmean=7.0)
    assert [r["id"] for r in rows] == ["P1", "P2"]
    assert rows[0]["organ"] == "vertebrae_L3" and rows[0]["region"] == "bone" and not rows[0]["below_10"]
    assert rows[1]["below_10"] and rows[1]["below_liver"] and abs(rows[1]["vol_ml"] - 27 * 0.064) < 1e-9
    assert (ids == 1).sum() == 27 and pet[ids == 1].max() == 25


def test_fdg_concordance_status():
    """An FDG lesion inside the dilated PSMA mask is concordant; one outside it is discordant with its full volume."""
    pet, org, mask = _vol()
    fdg = np.zeros_like(mask); fdg[4:7, 4:7, 4:7] = True; fdg[12:15, 25:28, 2:5] = True
    rows, _ = fdg_lesions(fdg, pet, mask, org, NAMES, SP)
    st = {r["status"] for r in rows}
    disc = next(r for r in rows if r["status"] == "discordant")
    assert st == {"concordant", "discordant"} and abs(disc["discordant_ml"] - 27 * 0.064) < 1e-9


def test_render_mip_writes_png(tmp_path):
    """render_mip writes a non-empty PNG for a two-panel MIP with labelled lesions."""
    pet, org, mask = _vol()
    pr, pid = psma_lesions(mask, pet, org, NAMES, SP, 7.0)
    fr, fid = fdg_lesions(mask, pet, mask, org, NAMES, SP)
    out = tmp_path / "mip.png"
    render_mip(pet, pet, pid, fid, pr, fr, SP, str(out))
    assert out.stat().st_size > 1000


def test_organ_uptake_excludes_lesions():
    """Organ background SUVmean excludes lesion voxels: L3 box (125 voxels) with a 27-voxel SUV-25 lesion gives mean 1 over 98 voxels."""
    from petct.anatomy import organ_uptake
    pet, org, mask = _vol()
    rows = {r["organ"]: r for r in organ_uptake(pet, org, NAMES, SP, exclude=mask, min_ml=0.0)}
    assert rows["vertebrae_L3"]["suv_mean"] == 1.0 and abs(rows["vertebrae_L3"]["vol_ml"] - 98 * 0.064) < 1e-9


def test_render_fused_writes_png(tmp_path):
    """render_fused writes a three-slice PET/CT PNG."""
    from petct.anatomy import render_fused
    pet, _, _ = _vol()
    ct = np.full(pet.shape, -1000.0); ct[:, 8:24, :] = 40.0  # body slab in AP
    out = tmp_path / "f.png"
    render_fused(ct, pet, SP, str(out), "PSMA", 15.0)
    assert out.stat().st_size > 1000


def test_psma_long_axis_inplane():
    """A 3x3x3-voxel lesion at 4 mm spacing has an in-plane long axis of 12 mm (bounding-box extent, as in psma_lesions.csv)."""
    pet, org, mask = _vol()
    rows, _ = psma_lesions(mask, pet, org, NAMES, SP, 7.0)
    assert rows[0]["long_axis_mm"] == 12.0
