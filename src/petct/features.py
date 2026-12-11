"""Lesion- and patient-level PET features for the TheraTrace-Check dataset.

All functions work on in-memory numpy volumes (AGENTS.md rule 6: no raw
imaging data on the Mac; tests use small synthetic arrays). Units
(AGENTS.md rule 8): PET voxels are SUVbw in g/mL, ``spacing_mm`` is
``(sx, sy, sz)`` in mm with one entry per numpy axis ``(x, y, z)`` of a
nibabel-loaded array, and volumes are in mL (1 mL = 1000 mm^3).
"""
from __future__ import annotations

import numpy as np  # voxel math
import pandas as pd  # lesion table / patient summary
from scipy import ndimage  # connected components, convolution, morphology
from scipy.spatial.distance import pdist  # pairwise centroid distances

import SimpleITK as sitk  # image wrapper required by pyradiomics

from petct.runlog import get_logger

try:  # pyradiomics is optional at runtime: without it radiomics_features returns {}
    from radiomics import featureextractor as _featureextractor
except ImportError:  # pragma: no cover - only hit on radiomics-less environments
    _featureextractor = None

log = get_logger(__name__)

# 26-connectivity = face + edge + corner neighbours, i.e. a 3x3x3 block of ones
_STRUCT26 = np.ones((3, 3, 3), dtype=int)

# Column order of the lesion table (also the CSV column order downstream)
_LESION_COLUMNS = [
    "case_id", "lesion_id", "n_voxels", "volume_ml", "suv_max", "suv_mean",
    "suv_peak", "tlg", "centroid_x_mm", "centroid_y_mm", "centroid_z_mm",
    "bbox_extent_mm_x", "bbox_extent_mm_y", "bbox_extent_mm_z",
]

# ALL seven IBSI/pyradiomics feature classes extracted per lesion: firstorder + shape + all five
# texture classes (glcm, glrlm, glszm, gldm, ngtdm). The stdmask Kaggle kernel
# (scripts/radiomics/build_kernel.py) concatenates this file, so it picks the full set up
# automatically -- no separate class list to keep in sync there.
_RADIOMICS_CLASSES = ("firstorder", "shape", "glcm", "glrlm", "glszm", "gldm", "ngtdm")


def label_lesions(mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Label 26-connected lesion components in a mask.

    Args:
        mask: label array; any non-zero voxel counts as lesion (same
            convention as ``petct.qc.qc_case``), so multi-label masks are
            merged into one lesion foreground.
    Returns:
        Tuple ``(labels, n)`` where ``labels`` is an int32 array of the same
        shape as ``mask`` with component ids 1..n (0 = background) and ``n``
        is the number of 26-connected components.
    """
    # structure=ones((3,3,3)) makes diagonal neighbours count as connected (26-conn)
    labels, n = ndimage.label(mask != 0, structure=_STRUCT26)
    return labels.astype(np.int32), int(n)


def _sphere_kernel(radius_mm: float, spacing_mm: tuple[float, float, float]) -> np.ndarray:
    """Boolean spherical structuring element of the given radius in mm.

    Args:
        radius_mm: sphere radius in mm.
        spacing_mm: voxel size ``(sx, sy, sz)`` in mm, one per numpy axis;
            offsets are scaled per axis so anisotropic grids are respected.
    Returns:
        Odd-shaped boolean array, True where the physical offset from the
        centre is <= radius_mm (axis 0 of the kernel maps to axis 0 of the
        array it is applied to).
    """
    sx, sy, sz = (float(s) for s in spacing_mm)  # per-axis spacing in mm
    # kernel half-extent in voxels per axis; ceil so the kernel always covers the sphere
    hx, hy, hz = (int(np.ceil(radius_mm / s)) for s in (sx, sy, sz))
    kx = np.arange(-hx, hx + 1) * sx  # physical offset along axis 0, mm
    ky = np.arange(-hy, hy + 1) * sy  # physical offset along axis 1, mm
    kz = np.arange(-hz, hz + 1) * sz  # physical offset along axis 2, mm
    dist_mm = np.sqrt(kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2)
    return dist_mm <= float(radius_mm)  # sphere of radius_mm in physical mm


def suv_peak_map(pet: np.ndarray, spacing_mm: tuple[float, float, float],
                 volume_ml: float = 1.0) -> np.ndarray:
    """Sphere-mean SUV map implementing the PERCIST/EANM SUVpeak definition.

    SUVpeak is defined as the maximum, over all sphere centres inside the
    lesion, of the mean SUV within a fixed-volume sphere (1 mL by default,
    radius ~6.2 mm). This function returns that sphere-mean for a sphere
    centred at *every* voxel, so ``suv_peak = suv_peak_map[lesion].max()``.

    Args:
        pet: PET volume in SUVbw g/mL, numpy axis order (x, y, z).
        spacing_mm: voxel size ``(sx, sy, sz)`` in mm, one per numpy axis;
            anisotropy is respected because offsets are scaled per axis.
        volume_ml: sphere volume in mL (default 1.0 mL = PERCIST SUVpeak).
    Returns:
        Float64 array of the same shape as ``pet`` with the sphere-mean SUV
        at each voxel. Computed with ``scipy.ndimage.convolve`` and a
        normalised spherical kernel, ``mode="constant"`` (cval=0): voxels
        within one sphere radius of the volume border average over zero
        padding, so their value is biased low -- a known, documented
        deviation for lesions touching the FOV edge.
    """
    sx, sy, sz = (float(s) for s in spacing_mm)  # per-axis spacing in mm
    # sphere radius in mm: V_mm3 = volume_ml * 1000, r = (3V / 4pi)^(1/3)
    r_mm = (3.0 * float(volume_ml) * 1000.0 / (4.0 * np.pi)) ** (1.0 / 3.0)
    kernel = _sphere_kernel(r_mm, spacing_mm).astype(np.float64)  # sphere in mm, anisotropy-aware
    kernel /= kernel.sum()  # normalised -> convolve yields the mean SUV inside the sphere
    # kernel is symmetric, so convolve == correlate here; cval=0 pads outside the FOV
    return ndimage.convolve(np.asarray(pet, dtype=np.float64), kernel, mode="constant", cval=0.0)


def lesion_table(pet: np.ndarray, mask: np.ndarray, spacing_mm: tuple[float, float, float],
                 case_id: str) -> pd.DataFrame:
    """One row of per-lesion PET metrics per 26-connected lesion component.

    Args:
        pet: PET volume in SUVbw g/mL, numpy axis order (x, y, z).
        mask: lesion mask; non-zero = lesion (see ``label_lesions``).
        spacing_mm: voxel size ``(sx, sy, sz)`` in mm, one per numpy axis.
        case_id: case id written into every row (join key downstream).
    Returns:
        DataFrame with columns ``_LESION_COLUMNS``: case_id, lesion_id
        (1..n after sorting by volume descending), n_voxels, volume_ml (mL),
        suv_max / suv_mean (SUVbw g/mL), suv_peak (max of the 1 mL
        sphere-mean map over the lesion voxels, PERCIST definition),
        tlg = suv_mean * volume_ml (g/mL * mL), centroid_x/y/z_mm
        (voxel-index centroid * spacing, mm), bbox_extent_mm_x/y/z (bounding
        box extent * spacing, mm). Empty mask -> empty DataFrame with the
        same columns.
    """
    spacing = tuple(float(s) for s in spacing_mm)  # mm per numpy axis
    voxel_mm3 = float(np.prod(spacing))  # one voxel in mm^3
    # Speed-up (Claude, 2026-11-30, RUNLOG P2 timing): work on the lesion bounding box padded by
    # the 1 mL sphere radius + 1 voxel. Every lesion voxel keeps its full sphere neighbourhood, so
    # suv_peak and all statistics are identical to the full-volume result; offset restores mm coordinates.
    offset = np.zeros(3, dtype=int)  # voxel offset of the crop in the original volume
    if np.any(mask):
        r_mm = (3.0 * 1000.0 / (4.0 * np.pi)) ** (1.0 / 3.0)  # radius of a 1 mL sphere, ~6.2 mm
        pad = [int(np.ceil(r_mm / s_)) + 1 for s_ in spacing]  # voxels per axis
        nz = np.argwhere(mask)
        lo = np.maximum(nz.min(0) - pad, 0); hi = np.minimum(nz.max(0) + 1 + np.array(pad), mask.shape)
        crop = tuple(slice(a, b) for a, b in zip(lo, hi))
        pet, mask, offset = pet[crop], mask[crop], lo
    labels, n = label_lesions(mask)
    peak = suv_peak_map(pet, spacing, volume_ml=1.0)  # PERCIST: 1 mL sphere means
    boxes = ndimage.find_objects(labels)  # one (sx, sy, sz) slice tuple per label id
    rows: list[dict] = []
    for lab in range(1, n + 1):
        vox = labels == lab  # boolean mask of this component
        n_vox = int(np.count_nonzero(vox))
        volume_ml = n_vox * voxel_mm3 / 1000.0  # mm^3 -> mL (AGENTS.md rule 8)
        suv = np.asarray(pet, dtype=np.float64)[vox]
        suv_mean = float(suv.mean())
        idx = np.argwhere(vox).mean(axis=0) + offset  # centroid in ORIGINAL voxel-index space
        sl = boxes[lab - 1]  # bounding-box slices of this label (find_objects is 1-based)
        rows.append({
            "case_id": case_id,
            "lesion_id": lab,  # re-numbered 1..n after the volume sort below
            "n_voxels": n_vox,
            "volume_ml": volume_ml,
            "suv_max": float(suv.max()),
            "suv_mean": suv_mean,
            "suv_peak": float(peak[vox].max()),  # sphere centre restricted to lesion voxels
            "tlg": suv_mean * volume_ml,  # total lesion glycolysis, SUVbw*mL
            "centroid_x_mm": float(idx[0] * spacing[0]),
            "centroid_y_mm": float(idx[1] * spacing[1]),
            "centroid_z_mm": float(idx[2] * spacing[2]),
            "bbox_extent_mm_x": float((sl[0].stop - sl[0].start) * spacing[0]),
            "bbox_extent_mm_y": float((sl[1].stop - sl[1].start) * spacing[1]),
            "bbox_extent_mm_z": float((sl[2].stop - sl[2].start) * spacing[2]),
        })
    df = pd.DataFrame(rows, columns=_LESION_COLUMNS)
    if len(df):
        # stable sort keeps the original label order for equal volumes -> deterministic ids
        df = df.sort_values("volume_ml", ascending=False, kind="stable").reset_index(drop=True)
        df["lesion_id"] = np.arange(1, len(df) + 1)  # lesion_id 1 = largest lesion
        df = df[_LESION_COLUMNS]  # restore the documented column order
    return df


def patient_summary(lesions: pd.DataFrame) -> dict:
    """Aggregate a lesion table into patient-level summary metrics.

    Args:
        lesions: DataFrame as returned by ``lesion_table`` (may be empty).
    Returns:
        Dict with n_lesions, mtv_ml (sum of volume_ml, mL), tlg_total (sum of
        tlg), suv_max and suv_peak_max (max over lesions, SUVbw g/mL),
        largest_lesion_ml (mL), dmax_mm (max Euclidean distance between any
        two lesion centroids in mm; 0.0 if fewer than 2 lesions -- a known
        lymphoma prognostic factor, e.g. bulky disease), dmax_bulk_mm (same
        but only between the largest lesion and every other lesion, mm).
        For an empty table: n_lesions 0, sums 0.0, SUV maxima NaN, dmax 0.0.
    """
    n = int(len(lesions))
    if n == 0:  # guard the max/sum calls below: empty series would raise or give 0
        return {"n_lesions": 0, "mtv_ml": 0.0, "tlg_total": 0.0,
                "suv_max": float("nan"), "suv_peak_max": float("nan"),
                "largest_lesion_ml": 0.0, "dmax_mm": 0.0, "dmax_bulk_mm": 0.0}
    cent = lesions[["centroid_x_mm", "centroid_y_mm", "centroid_z_mm"]].to_numpy(dtype=float)
    if n < 2:
        dmax = 0.0  # a single lesion has no inter-lesion distance by definition
    else:
        dmax = float(pdist(cent).max())  # all pairwise centroid distances, mm
    i_bulk = int(np.argmax(lesions["volume_ml"].to_numpy()))  # position of the largest lesion (ties -> first row)
    if n < 2:
        dmax_bulk = 0.0
    else:
        # distances from the largest lesion's centroid to all others (row 0 of the centred diff)
        dmax_bulk = float(np.linalg.norm(cent - cent[i_bulk], axis=1).max())
    return {
        "n_lesions": n,
        "mtv_ml": float(lesions["volume_ml"].sum()),
        "tlg_total": float(lesions["tlg"].sum()),
        "suv_max": float(lesions["suv_max"].max()),
        "suv_peak_max": float(lesions["suv_peak"].max()),
        "largest_lesion_ml": float(lesions["volume_ml"].max()),
        "dmax_mm": dmax,
        "dmax_bulk_mm": dmax_bulk,
    }


def _to_sitk(arr: np.ndarray, spacing_mm: tuple[float, float, float]) -> sitk.Image:
    """Convert a numpy volume to a SimpleITK image with correct geometry.

    nibabel loads arrays as numpy (x, y, z), while ``sitk.GetImageFromArray``
    expects the array in (z, y, x) order (numpy last axis = ITK fastest axis
    = image x). We therefore transpose axes (2, 1, 0); the patient-space
    spacing stays (sx, sy, sz) because image axis x maps back to numpy axis 0
    after the transpose, so ``SetSpacing`` takes ``spacing_mm`` unchanged.

    Args:
        arr: numpy array in (x, y, z) order.
        spacing_mm: voxel size (sx, sy, sz) in mm, one per numpy axis.
    Returns:
        sitk.Image with size (nx, ny, nz) and spacing (sx, sy, sz) mm.
    """
    img = sitk.GetImageFromArray(np.transpose(np.asarray(arr), (2, 1, 0)))  # (x,y,z) -> (z,y,x)
    img.SetSpacing(tuple(float(s) for s in spacing_mm))  # spacing order is patient (x,y,z)
    return img


def radiomics_features(pet: np.ndarray, mask_lesion: np.ndarray,
                       spacing_mm: tuple[float, float, float], cfg: dict) -> dict:
    """pyradiomics features of one lesion (IBSI-style settings from cfg).

    Args:
        pet: PET volume in SUVbw g/mL, numpy axis order (x, y, z).
        mask_lesion: binary mask of this single lesion (1 = lesion).
        spacing_mm: voxel size ``(sx, sy, sz)`` in mm, one per numpy axis.
        cfg: parsed configs/data.yaml; the ``radiomics`` sub-dict provides
            binWidth (SUVbw grey levels), resampledPixelSpacing (mm),
            min_volume_ml (mL). The interpolator is fixed to sitkBSpline and
            the label to 1; ALL seven IBSI classes are enabled (firstorder,
            shape, glcm, glrlm, glszm, gldm, ngtdm -- see _RADIOMICS_CLASSES),
            with the existing settings binWidth 0.25 SUVbw and 2 mm isotropic
            resampling kept unchanged.
    Returns:
        Dict of feature name -> float, keys prefixed ``original_`` etc.,
        with all ``diagnostics_`` keys dropped. Returns {} (and logs a
        warning) if the lesion is smaller than ``min_volume_ml`` -- texture
        features are unstable on tiny VOIs per IBSI guidance -- or if
        pyradiomics is not importable (error log).
    """
    rad = (cfg or {}).get("radiomics", {})  # missing sub-dict -> defaults below
    spacing = tuple(float(s) for s in spacing_mm)
    volume_ml = float(np.count_nonzero(mask_lesion)) * float(np.prod(spacing)) / 1000.0
    min_vol = float(rad.get("min_volume_ml", 1.0))  # mL
    if volume_ml < min_vol:
        # texture on a handful of voxels is dominated by discretisation noise (IBSI)
        log.warning("Lesion %.4f mL < radiomics.min_volume_ml %.2f mL: skipping texture (unstable VOI)",
                    volume_ml, min_vol)
        return {}
    if _featureextractor is None:
        log.error("pyradiomics not importable: radiomics_features returns {}")
        return {}
    # Speed-up (Claude): crop to the lesion box + 10 voxels; pyradiomics itself only uses the mask
    # box + padDistance (5 voxels), so features are unchanged while SimpleITK copies ~1000x less data.
    nz = np.argwhere(mask_lesion)
    lo = np.maximum(nz.min(0) - 10, 0); hi = np.minimum(nz.max(0) + 11, mask_lesion.shape)
    crop = tuple(slice(a, b) for a, b in zip(lo, hi))
    pet, mask_lesion = pet[crop], mask_lesion[crop]
    settings = {
        "binWidth": float(rad.get("binWidth", 0.25)),  # SUVbw grey-level bin width
        "resampledPixelSpacing": [float(v) for v in rad.get("resampledPixelSpacing", [2.0, 2.0, 2.0])],
        "interpolator": "sitkBSpline",  # smooth interpolation before resampling
        "label": 1,  # the lesion mask is binary with value 1
    }
    extractor = _featureextractor.RadiomicsFeatureExtractor(**settings)
    extractor.disableAllFeatures()  # start from a clean slate, enable only IBSI classes
    for cls in _RADIOMICS_CLASSES:
        extractor.enableFeatureClassByName(cls)
    pet_img = _to_sitk(pet, spacing)  # numpy (x,y,z) -> SimpleITK (z,y,x) + spacing
    mask_img = _to_sitk(np.asarray(mask_lesion, dtype=np.uint8), spacing)
    result = extractor.execute(pet_img, mask_img)
    # drop pyradiomics' diagnostics_* metadata; a few GLCM features come back complex
    # with a ~1e-17 imaginary part (numerical noise), so take the real part explicitly
    # instead of letting float() cast with a ComplexWarning; result is JSON-serialisable
    return {k: (float(np.real(v)) if np.iscomplexobj(v) else float(v))
            for k, v in result.items() if not k.startswith("diagnostics_")}


def liver_reference(pet: np.ndarray, liver_mask: np.ndarray,
                    spacing_mm: tuple[float, float, float], erode_mm: float = 10.0) -> dict:
    """Liver SUV reference and the PERCIST liver threshold from an eroded liver.

    The liver mask is eroded by ``erode_mm`` to avoid boundary partial-volume
    and large vessels, then mean/SD of SUV are taken inside the eroded mask.

    Documented deviation from PERCIST: PERCIST specifies SUL (lean-body-mass
    SUV) measured in a 3 cm sphere in the right liver lobe; this dataset has
    SUVbw only (no height/sex for all studies), so we use the mean/SD of the
    eroded whole liver and the threshold 1.5*mean + 2*SD.

    Args:
        pet: PET volume in SUVbw g/mL, numpy axis order (x, y, z).
        liver_mask: liver segmentation; non-zero = liver.
        spacing_mm: voxel size ``(sx, sy, sz)`` in mm, one per numpy axis.
        erode_mm: erosion distance in mm (default 10 mm).
    Returns:
        Dict with liver_suv_mean, liver_suv_sd (population SD, ddof=0,
        SUVbw g/mL), liver_voxels (count in the eroded mask) and
        percist_threshold = 1.5*mean + 2*SD (SUVbw g/mL). If the eroded mask
        is empty, liver_suv_mean / liver_suv_sd / percist_threshold are NaN,
        liver_voxels is 0, and a warning is logged.
    """
    spacing = tuple(float(s) for s in spacing_mm)
    mask = np.asarray(liver_mask) != 0
    # erosion by a ball of radius erode_mm (mm): binary_erosion keeps a voxel only
    # where the whole spherical structure fits inside the liver; border_value=0
    # treats outside the FOV as background, so the liver rim is eroded too
    structure = _sphere_kernel(float(erode_mm), spacing)  # anisotropy-aware ball in mm
    eroded = ndimage.binary_erosion(mask, structure=structure, border_value=0)
    n = int(np.count_nonzero(eroded))
    if n == 0:
        log.warning("liver_reference: eroded liver empty (erode_mm=%.1f mm) -> NaN reference", erode_mm)
        return {"liver_suv_mean": float("nan"), "liver_suv_sd": float("nan"),
                "liver_voxels": 0, "percist_threshold": float("nan")}
    vals = np.asarray(pet, dtype=np.float64)[eroded]
    mean = float(vals.mean())
    sd = float(vals.std())  # population SD (ddof=0): the whole eroded liver is the sample
    return {"liver_suv_mean": mean, "liver_suv_sd": sd, "liver_voxels": n,
            "percist_threshold": 1.5 * mean + 2.0 * sd}  # PERCIST-style liver threshold


def _dominant_organ(region: np.ndarray, organ_seg: np.ndarray,
                    organ_names: dict[int, str]) -> str | None:
    """Organ label with the largest voxel overlap inside ``region``, or None.

    Args:
        region: boolean array; only voxels where it is True are considered.
        organ_seg: integer organ segmentation (0 = background).
        organ_names: mapping organ label -> name; unknown labels fall back to
            their decimal string so no organ is ever silently dropped.
    Returns:
        Organ name of the most frequent non-zero label inside ``region``
        (ties broken by the smaller label, since np.unique is sorted ->
        deterministic), or None if ``region`` contains no organ voxel.
    """
    vals, counts = np.unique(organ_seg[region], return_counts=True)
    keep = vals != 0  # background label 0 never counts as an organ
    if not np.any(keep):
        return None
    vals, counts = vals[keep], counts[keep]
    best = int(vals[int(np.argmax(counts))])  # argmax picks the first max -> smallest label on ties
    return organ_names.get(best, str(best))


def assign_organs(lesion_labels: np.ndarray, organ_seg: np.ndarray,
                  organ_names: dict[int, str]) -> dict[int, str]:
    """Assign each lesion the organ it anatomically belongs to.

    Args:
        lesion_labels: int array of lesion component ids (0 = background), as
            returned by ``label_lesions``.
        organ_seg: integer organ segmentation on the same grid (0 = background).
        organ_names: mapping organ label -> organ name.
    Returns:
        Dict ``{lesion_id: organ_name}``. The organ with the largest voxel
        overlap with the lesion wins; if the lesion overlaps no organ, it is
        dilated by up to 3 voxels (26-connectivity, one iteration at a time)
        and the nearest organ found that way wins; if still nothing, the
        lesion is assigned ``"other_soft_tissue"``.
    """
    out: dict[int, str] = {}
    for lab in (int(v) for v in np.unique(lesion_labels) if v != 0):  # sorted -> deterministic
        vox = lesion_labels == lab
        organ = _dominant_organ(vox, organ_seg, organ_names)
        if organ is None:
            dil = vox
            for _ in range(3):  # dilate 1, 2, then 3 voxels; stop at the first organ hit
                dil = ndimage.binary_dilation(dil, structure=_STRUCT26)
                organ = _dominant_organ(dil, organ_seg, organ_names)
                if organ is not None:
                    break
        out[lab] = organ if organ is not None else "other_soft_tissue"
    return out
