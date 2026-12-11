"""Anatomical context for the reporter: per-lesion organ, criterion status, and labelled PSMA/FDG MIPs.

All arrays are in PSMA PET space, numpy (z, y, x) order as returned by SimpleITK.GetArrayFromImage; spacing is
given in SimpleITK (x, y, z) order in mm. PET values are SUVbw (g/mL), volumes mL.

PSMA lesion IDs are "P1, P2, ..." by descending SUVmax; FDG lesion IDs "F1, F2, ..." by descending FDG SUVmax.
The same IDs are printed on the MIP and listed in the table, so a sentence such as "F2 in the right iliac bone
is FDG+/PSMA-" can be checked: F2's organ and status are known.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from petct.report_features import _region_of_organ
from petct.runlog import get_logger

log = get_logger(__name__)

STRUCT26 = np.ones((3, 3, 3), dtype=bool)  # 26-connectivity, same as sitk.ConnectedComponent(fullyConnected=True)
MEASURABLE_ML = 0.5  # same "measurable" cut-off as scripts/pipeline/discordance_local.py (~1 cm sphere)
TheraP_MIN_SUV = 10.0  # TheraP: every measurable PSMA lesion SUVmax >= 10
DISCORDANT_MIN_ML = 0.1  # an FDG lesion is called discordant when >= 0.1 mL of it lies outside the dilated PSMA mask


def organ_of(lesion: np.ndarray, org_lab: np.ndarray, names: dict[int, str], max_dilate: int = 3) -> str:
    """Organ a lesion lies in: majority non-zero TotalSegmentator label inside it, else in a 1..3-voxel shell.

    Args:
        lesion: bool array, one lesion.
        org_lab: int array of TotalSegmentator v2 labels (0 = background), same grid.
        names: label id -> organ name (data_meta/totseg_v2_total_labels.json, int keys).
        max_dilate: largest shell (voxels) searched when the lesion itself has no organ label.
    Returns:
        Organ name, or "soft_tissue" when no organ is within max_dilate voxels (e.g. lymph nodes, which the
        TotalSegmentator 'total' task does not label).
    """
    region = lesion
    for k in range(max_dilate + 1):
        if k:  # k = 0 tries the lesion itself; then grow one voxel at a time
            region = ndimage.binary_dilation(lesion, STRUCT26, iterations=k)
        labs = org_lab[region]
        labs = labs[labs > 0]  # ignore background
        if labs.size:
            return names.get(int(np.bincount(labs).argmax()), "unknown")  # majority label
    return "soft_tissue"


def _centroid_mm(mask: np.ndarray, spacing: tuple[float, float, float]) -> tuple[float, float, float]:
    """Centroid of a mask in mm, returned as (x, y, z) to match SimpleITK spacing order."""
    z, y, x = np.argwhere(mask).mean(axis=0)  # voxel indices (z, y, x)
    return x * spacing[0], y * spacing[1], z * spacing[2]


def psma_lesions(mask: np.ndarray, pet: np.ndarray, org_lab: np.ndarray, names: dict[int, str],
                 spacing: tuple[float, float, float], liver_suvmean: float) -> tuple[list[dict], np.ndarray]:
    """Per-lesion PSMA table with organ and criterion status.

    Args:
        mask: bool PSMA lesion mask.  pet: PSMA SUVbw.  org_lab: totseg labels.  names: id -> organ.
        spacing: (x, y, z) mm.  liver_suvmean: PSMA liver SUVmean (SUVbw), NaN if unknown.
    Returns:
        (rows, id_map): rows sorted by SUVmax desc with id "P<k>", organ, region, suv_max, vol_ml, long_axis_mm, measurable,
        below_10 (measurable and SUVmax < 10), below_liver (measurable and SUVmax <= liver SUVmean);
        id_map is an int array where lesion "P<k>" has value k (0 = background).
    """
    vml = float(np.prod(spacing)) / 1000.0  # mL per voxel
    lab, n = ndimage.label(mask, STRUCT26)
    rows = []
    for i in range(1, n + 1):
        m = lab == i
        vol, mx = m.sum() * vml, float(pet[m].max())
        meas = vol >= MEASURABLE_ML
        organ = organ_of(m, org_lab, names)
        idx = np.argwhere(m)
        ext = (idx.max(0) - idx.min(0) + 1) * np.array(spacing[::-1])  # (z, y, x) extents in mm
        rows.append({"label": i, "organ": organ, "region": _region_of_organ(organ), "suv_max": mx, "vol_ml": vol,
                     "long_axis_mm": float(max(ext[1], ext[2])),  # in-plane long axis, same as scripts/pipeline/lesions_and_regqc.py
                     "measurable": bool(meas), "below_10": bool(meas and mx < TheraP_MIN_SUV),
                     "below_liver": bool(meas and np.isfinite(liver_suvmean) and mx <= liver_suvmean),
                     **dict(zip(("cx_mm", "cy_mm", "cz_mm"), _centroid_mm(m, spacing)))})
    rows.sort(key=lambda r: -r["suv_max"])  # P1 = hottest
    id_map = np.zeros(lab.shape, np.int32)
    for k, r in enumerate(rows, 1):
        id_map[lab == r.pop("label")] = k
        r["id"] = f"P{k}"
    return rows, id_map


def fdg_lesions(fdg_mask: np.ndarray, fdg_pet: np.ndarray, psma_dilated: np.ndarray, org_lab: np.ndarray,
                names: dict[int, str], spacing: tuple[float, float, float]) -> tuple[list[dict], np.ndarray]:
    """Per-lesion FDG table (FDG mask and PET already resampled to PSMA space) with concordance status.

    Args:
        fdg_mask: bool FDG lesion mask in PSMA space.  fdg_pet: FDG SUVbw in PSMA space.
        psma_dilated: bool PSMA mask dilated by the registration margin (10 mm in the main analysis).
        org_lab: PSMA-space totseg labels.  names: id -> organ.  spacing: (x, y, z) mm.
    Returns:
        (rows, id_map): rows sorted by FDG SUVmax desc with id "F<k>", organ, region, fdg_suv_max, vol_ml,
        discordant_ml (part outside psma_dilated) and status "discordant" (>= 0.1 mL outside) or "concordant".
    """
    vml = float(np.prod(spacing)) / 1000.0
    lab, n = ndimage.label(fdg_mask, STRUCT26)
    rows = []
    for i in range(1, n + 1):
        m = lab == i
        disc = (m & ~psma_dilated).sum() * vml  # FDG+/PSMA- part of this lesion
        organ = organ_of(m, org_lab, names)
        rows.append({"label": i, "organ": organ, "region": _region_of_organ(organ), "fdg_suv_max": float(fdg_pet[m].max()),
                     "vol_ml": m.sum() * vml, "discordant_ml": disc,
                     "status": "discordant" if disc >= DISCORDANT_MIN_ML else "concordant",
                     **dict(zip(("cx_mm", "cy_mm", "cz_mm"), _centroid_mm(m, spacing)))})
    rows.sort(key=lambda r: -r["fdg_suv_max"])
    id_map = np.zeros(lab.shape, np.int32)
    for k, r in enumerate(rows, 1):
        id_map[lab == r.pop("label")] = k
        r["id"] = f"F{k}"
    return rows, id_map


def render_mip(psma_pet, fdg_pet, psma_ids, fdg_ids, psma_rows, fdg_rows, spacing, out_png: str,
               max_labels: int | None = None, psma_vmax: float = 15.0, fdg_vmax: float = 8.0) -> None:
    """Side-by-side coronal MIPs (PSMA | FDG, both in PSMA space) with colour-coded, ID-labelled lesion contours.

    PSMA panel: green = meets the lesion criteria, orange = measurable but below SUVmax 10 or <= liver.
    FDG panel: blue = concordant, red = discordant (FDG+/PSMA-). Up to max_labels IDs per panel are printed
    (all discordant FDG lesions first, then by SUVmax), so the picture stays legible.

    Args:
        psma_pet, fdg_pet: SUVbw arrays (z, y, x).  psma_ids, fdg_ids: id maps from psma_lesions/fdg_lesions.
        psma_rows, fdg_rows: the matching tables.  spacing: (x, y, z) mm.  out_png: output path.
        max_labels: IDs printed per panel (None = all, so every lesion in DATA is visible on the image).  psma_vmax, fdg_vmax: display window upper bounds (SUVbw).
    """
    import matplotlib
    matplotlib.use("Agg")  # headless
    import matplotlib.pyplot as plt

    aspect = spacing[2] / spacing[0]  # coronal image rows are z, columns x
    fig, axes = plt.subplots(1, 2, figsize=(10, 10 * psma_pet.shape[0] * aspect / psma_pet.shape[2] / 2 + 0.6), dpi=110)
    panels = [("PSMA", psma_pet, psma_ids, psma_rows, psma_vmax,
               lambda r: "orange" if (r["below_10"] or r["below_liver"]) else "lime"),
              ("FDG", fdg_pet, fdg_ids, fdg_rows, fdg_vmax,
               lambda r: "red" if r["status"] == "discordant" else "deepskyblue")]
    for ax, (title, pet, ids, rows, vmax, colour) in zip(axes, panels):
        ax.imshow(pet.max(axis=1), cmap="gray_r", vmin=0, vmax=vmax, origin="lower", aspect=aspect)  # MIP over y
        ranked = sorted(rows, key=lambda r: (r.get("status") != "discordant", rows.index(r)))  # discordant first
        for k, r in enumerate(rows, 1):
            proj = (ids == k).any(axis=1)  # lesion footprint on the coronal plane
            ax.contour(proj, levels=[0.5], colors=[colour(r)], linewidths=0.8, origin="lower")
        for r in ranked[:max_labels] if max_labels else ranked:
            ax.text(r["cx_mm"] / spacing[0] + 4, r["cz_mm"] / spacing[2], r["id"], color=colour(r), fontsize=6,
                    fontweight="bold")
        ax.set_title(f"{title} MIP (coronal, SUV 0-{vmax:g})", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def organ_uptake(pet: np.ndarray, org_lab: np.ndarray, names: dict[int, str], spacing: tuple[float, float, float],
                 exclude: np.ndarray | None = None, min_ml: float = 1.0) -> list[dict]:
    """Background uptake per TotalSegmentator organ (lesion voxels excluded), for organ-by-organ reporting.

    Args:
        pet: SUVbw array.  org_lab: totseg labels on the same grid.  names: id -> organ name.
        spacing: (x, y, z) mm.  exclude: bool mask removed before the statistics (expert lesions), or None.
        min_ml: organs with less remaining volume are skipped (partial field of view, tiny structures).
    Returns:
        Rows {organ, suv_mean, suv_max, vol_ml} for every organ present, in label order.
    """
    vml = float(np.prod(spacing)) / 1000.0
    keep = ~exclude if exclude is not None else np.ones(pet.shape, bool)
    rows = []
    for lab in np.unique(org_lab[org_lab > 0]):
        m = (org_lab == lab) & keep
        if m.sum() * vml < min_ml:
            continue
        v = pet[m]
        rows.append({"organ": names.get(int(lab), "unknown"), "suv_mean": float(v.mean()), "suv_max": float(v.max()),
                     "vol_ml": float(m.sum() * vml)})
    return rows


def render_fused(ct: np.ndarray, pet: np.ndarray, spacing: tuple[float, float, float], out_png: str, title: str,
                 pet_vmax: float, fractions=(0.35, 0.5, 0.65)) -> None:
    """Three coronal PET/CT fusion slices (PET2Rep-style key slices), CT and PET on the same grid.

    Slices are taken at fixed fractions of the body's anterior-posterior extent (body = CT > -500 HU), so the
    choice does not depend on any lesion mask (identical for every label source).

    Args:
        ct: CT in HU on the PET grid.  pet: SUVbw.  spacing: (x, y, z) mm.  out_png: path.  title: panel title.
        pet_vmax: PET colour window upper bound (SUVbw).  fractions: AP positions of the three slices.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    body_y = np.where((ct > -500).any(axis=(0, 2)))[0]  # array axis 1 = y (AP)
    y0, y1 = (body_y.min(), body_y.max()) if body_y.size else (0, ct.shape[1] - 1)
    aspect = spacing[2] / spacing[0]
    fig, axes = plt.subplots(1, 3, figsize=(12, 12 * ct.shape[0] * aspect / ct.shape[2] / 3 + 0.6), dpi=100)
    for ax, f in zip(axes, fractions):
        y = int(y0 + f * (y1 - y0))
        ax.imshow(ct[:, y, :], cmap="gray", vmin=-160, vmax=240, origin="lower", aspect=aspect)  # soft-tissue window
        p = pet[:, y, :]
        ax.imshow(np.ma.masked_less(p, 0.5), cmap="hot", vmin=0, vmax=pet_vmax, alpha=0.55, origin="lower", aspect=aspect)
        ax.set_title(f"{title} coronal {int(f * 100)}% AP", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
