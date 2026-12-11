"""Standardised (EANM 41%-of-SUVmax) lesion masks and mask-stability helpers.

Why this module exists (docs/DATA.md, ERRORS.md E13): expert lesion masks in
autoPET III include near-zero-SUV background -- 65% of lung lesions contain
voxels with SUV < 1 -- so texture features computed on the raw expert mask
encoded *where inside the lung the mask sat*, not tumour biology.
``standardise_mask`` applies the EANM/SNMMI fixed 41%-of-SUVmax threshold
inside each expert lesion, giving one uniform, reader-independent definition
of the active tumour volume. ``perturb_mask`` then shrinks/grows that
standardised mask by exactly one voxel so a downstream ``icc_3_1`` filter can
keep only features that are stable to small mask perturbations.

Units (AGENTS.md rule 8): PET voxels are SUVbw in g/mL, volumes in mL,
spacings in mm; masks here are voxel grids, so "voxel" is the unit of mask
sizes. Pure functions on numpy arrays -- no I/O, no raw data on the Mac
(AGENTS.md rule 6).
"""
from __future__ import annotations

import numpy as np  # voxel math
from scipy import ndimage  # connected components, binary morphology

from petct.runlog import get_logger

log = get_logger(__name__)

# 26-connected block (face + edge + corner neighbours) for component labelling;
# named _CONN26 (not _STRUCT26) so the flat Kaggle kernel built by
# scripts/radiomics/build_kernel.py does not collide with petct.features._STRUCT26
_CONN26 = np.ones((3, 3, 3), dtype=int)

# 6-connected 3x3x3 cross (face neighbours only): a one-voxel erosion/dilation
# with this structure moves the mask surface perpendicular to itself, never
# diagonally, so the perturbed mask stays within one voxel (L1) of the original
_STRUCT_CROSS6 = np.zeros((3, 3, 3), dtype=bool)
_STRUCT_CROSS6[1, 1, 1] = True  # centre
_STRUCT_CROSS6[1, 1, 0] = _STRUCT_CROSS6[1, 1, 2] = True  # +- axis 2
_STRUCT_CROSS6[1, 0, 1] = _STRUCT_CROSS6[1, 2, 1] = True  # +- axis 1
_STRUCT_CROSS6[0, 1, 1] = _STRUCT_CROSS6[2, 1, 1] = True  # +- axis 0

# erosion floor: below this many voxels, texture features are pure
# discretisation noise (IBSI guidance, cf. radiomics.min_volume_ml in configs/data.yaml)
_EROSION_FLOOR_VOXELS = 10


def standardise_mask(pet: np.ndarray, lesion_mask: np.ndarray, frac: float = 0.41) -> np.ndarray:
    """Fixed-threshold (EANM 41% of SUVmax) sub-volume of one lesion.

    Why: expert masks contain near-zero-SUV background voxels (65% of lung
    lesions have SUV<1 voxels), so features on the raw mask measure mask
    location, not tumour. Keeping only voxels with SUV >= frac * lesion SUVmax
    gives a uniform definition of the active tumour volume across all lesions.

    Args:
        pet: PET volume in SUVbw g/mL, numpy axis order (x, y, z); assumed
            finite (QC-passed data).
        lesion_mask: mask of ONE lesion component (non-zero = lesion), same
            shape as ``pet``.
        frac: fraction of the lesion SUVmax used as the threshold; default 0.41
            is the EANM/SNMMI fixed-threshold convention.
    Returns:
        Boolean array of shape ``pet.shape``: the voxels inside
        ``lesion_mask`` with SUV >= frac * SUVmax(lesion), restricted to the
        largest 26-connected component that contains the SUVmax voxel
        (disconnected threshold islands are dropped). All-False if the lesion
        is empty or no voxel reaches the threshold.
    """
    pet = np.asarray(pet, dtype=np.float64)  # SUVbw g/mL
    lesion = np.asarray(lesion_mask) != 0  # any non-zero voxel counts as lesion
    if not lesion.any():
        log.warning("standardise_mask: empty lesion mask -> empty result")
        return np.zeros(pet.shape, dtype=bool)
    suv_max = float(pet[lesion].max())  # lesion SUVmax, SUVbw g/mL
    thr = float(frac) * suv_max  # EANM fixed threshold, SUVbw g/mL
    std = lesion & (pet >= thr)  # voxels inside the expert mask above the 41% threshold
    if not std.any():  # degenerate: e.g. all-negative SUV makes thr > SUVmax
        log.warning("standardise_mask: no voxel >= %.2f * SUVmax(%.3f) -> empty result", frac, suv_max)
        return np.zeros(pet.shape, dtype=bool)
    labels, _ = ndimage.label(std, structure=_CONN26)  # 26-connected components of the thresholded volume
    max_vox = lesion & (pet >= suv_max)  # all voxels attaining the lesion maximum
    comps = np.unique(labels[max_vox])  # components containing a SUVmax voxel
    comps = comps[comps > 0]  # drop 0 (background) in case no max voxel is inside std
    if comps.size == 0:  # SUVmax below the threshold (negative SUV): fall back to the largest component
        log.warning("standardise_mask: SUVmax voxel below threshold -> largest component kept")
        comps = np.arange(1, int(labels.max()) + 1)
    sizes = np.bincount(labels.ravel())  # component sizes, index = label id
    best = int(comps[np.argmax(sizes[comps])])  # largest component among those containing a SUVmax voxel
    out = labels == best
    n_dropped = int(std.sum() - out.sum())
    if n_dropped:
        log.info("standardise_mask: dropped %d satellite voxel(s) outside the SUVmax component", n_dropped)
    return out


def perturb_mask(mask: np.ndarray, mode: str, restrict: np.ndarray | None = None) -> np.ndarray:
    """One-voxel binary erosion/dilation of a mask with a 6-connectivity cross.

    Why: radiomics texture is sensitive to small mask changes; an eroded and a
    dilated copy of the standardised mask let the caller compute ICC(3,1)
    across mask variants and keep only stable features.

    Args:
        mask: binary mask (non-zero = inside), any shape.
        mode: "erode" (``scipy.ndimage.binary_erosion``) or "dilate"
            (``binary_dilation``); both use a 3x3x3 cross structure
            (6-connectivity: face neighbours only).
        restrict: optional binary array of the same shape; for "dilate" the
            result is ANDed with it (e.g. to stay inside an allowed region);
            ignored for "erode".
    Returns:
        Boolean array of the same shape as ``mask``. For "erode": if the
        eroded mask would have fewer than 10 voxels, the ORIGINAL mask is
        returned instead and a warning is logged (texture on <10 voxels is
        discretisation noise). border_value=0: voxels at the volume border are
        treated as outside, so masks touching the FOV edge erode there too.
    Raises:
        ValueError: ``mode`` is not "erode" or "dilate".
    """
    m = np.asarray(mask) != 0  # normalise any label array to bool
    if mode == "erode":
        out = ndimage.binary_erosion(m, structure=_STRUCT_CROSS6, border_value=0)
        n_out = int(np.count_nonzero(out))
        if n_out < _EROSION_FLOOR_VOXELS:
            # erosion floor: keep the original mask rather than a <10-voxel unstable VOI
            log.warning("perturb_mask: erosion leaves %d voxels (< %d) -> returning original mask (%d voxels)",
                        n_out, _EROSION_FLOOR_VOXELS, int(np.count_nonzero(m)))
            return m.copy()
        return out
    if mode == "dilate":
        out = ndimage.binary_dilation(m, structure=_STRUCT_CROSS6, border_value=0)
        if restrict is not None:
            out = out & (np.asarray(restrict) != 0)  # stay inside the allowed region
        return out
    raise ValueError(f"perturb_mask: mode must be 'erode' or 'dilate', got {mode!r}")


def icc_3_1(a: np.ndarray) -> float:
    """ICC(3,1): two-way mixed model, single measures, consistency (Shrout & Fleiss 1979).

    Used as the stability filter: rows = lesions/subjects, columns = mask
    variants (expert / std41 / std41_erode / std41_dilate) or raters; a
    feature with high ICC(3,1) is stable to the mask perturbation.
    Same ANOVA formula as ``petct.stats.icc_3_1``, plus NaN-row dropping.

    Args:
        a: (n_subjects, k_raters) array of values (e.g. a radiomics feature in
            its native units across k mask variants); rows containing any NaN
            are dropped before the ANOVA (NaN-safe).
    Returns:
        ICC in [-1, 1] from the two-way ANOVA mean squares MS_R (between
        subjects, df n-1) and MS_E (residual, df (n-1)(k-1)):
        (MS_R - MS_E) / (MS_R + (k-1) * MS_E). NaN if fewer than 2 complete
        rows or 2 columns, or if the denominator is 0 (degenerate data).
    Raises:
        ValueError: ``a`` is not a 2-D array.
    """
    a = np.asarray(a, dtype=float)
    if a.ndim != 2:
        raise ValueError(f"icc_3_1: expected a 2-D (n_subjects, k_raters) array, got shape {a.shape}")
    a = a[~np.isnan(a).any(axis=1)]  # drop incomplete rows so one NaN cannot poison the ANOVA
    n, k = a.shape  # n subjects, k raters/measurements
    if n < 2 or k < 2:
        log.warning("icc_3_1: need >= 2 complete rows and >= 2 columns, got n=%d k=%d -> NaN", n, k)
        return float("nan")
    grand = a.mean()  # grand mean over all n*k cells
    row = a.mean(axis=1, keepdims=True)  # per-subject mean (removes the subject effect)
    col = a.mean(axis=0, keepdims=True)  # per-rater mean (removes the rater bias)
    ms_r = k * float(((row[:, 0] - grand) ** 2).sum()) / (n - 1)  # between-subject mean square, df n-1
    resid = a - row - col + grand  # residual of the additive two-way model (no interaction in ICC(3,1))
    ms_e = float((resid ** 2).sum()) / ((n - 1) * (k - 1))  # error mean square, df (n-1)(k-1)
    denom = ms_r + (k - 1) * ms_e  # ICC(3,1) denominator; 0 only for degenerate data
    return float((ms_r - ms_e) / denom) if denom > 0 else float("nan")
