"""Interpretable per-patient report table for the MedGemma reporter (PET-NumFact).

WHY this module exists: the LLM reporter must verbalise numbers it can trust, so every
quantity that goes into the report table is computed here as a pure function and rounded
to the exact precision PET-NumFact checks (SUV 1 decimal, volumes mL 1 decimal, distances
mm 0 decimals). Raw texture values are never shown to the LLM — only tertile labels
(``heterogeneity_score``), because an LLM can verbalise a tertile, not an entropy.

Pure functions on numpy/scipy/pandas — no I/O, no model, no raw data on the Mac
(AGENTS.md rule 6). Units (AGENTS.md rule 8): PET voxels are SUVbw in g/mL, volumes are
in mL (1 mL = 1000 mm^3), distances/spacings in mm, TLG in the g·mL convention
(SUVmean [g/mL] x MTV [mL]).
"""
from __future__ import annotations

import numpy as np  # voxel/centroid math, quantiles
import pandas as pd  # lesion table / cohort z-scores
from scipy import ndimage  # centroids of label components
from scipy.spatial.distance import pdist  # pairwise centroid distances

from petct.runlog import get_logger

log = get_logger(__name__)

# Radiomics features z-scored for the heterogeneity label: the three entropy features are
# the classic, mask-stable heterogeneity descriptors (firstorder + GLCM + GLSZM entropy)
DEFAULT_STABLE_FEATURES = (
    "original_firstorder_Entropy",
    "original_glcm_JointEntropy",
    "original_glszm_ZoneEntropy",
)

# Lesions below this volume get heterogeneity "n/a": texture on a tiny VOI is dominated by
# discretisation noise (IBSI guidance, same floor as radiomics.min_volume_ml)
MIN_HETEROGENEITY_ML = 1.0

# The four dissemination regions of the report. Organ names are the totseg v2 total names
# from data_meta/totseg_v2_total_labels.json (117 classes).
REGIONS = ("bone", "nodal", "visceral", "prostate_pelvis")

# Bone = the skeletal totseg names; same name keys as scripts/flip_analysis.BONE_NAME_KEYS so
# the report and the bone-FP analysis agree on what "bone" means (vertebrae*, rib_*, sacrum,
# hip_*, femur_*, humerus_*, scapula_*, clavicula_*, sternum, skull)
_BONE_NAME_KEYS = ("vertebrae", "rib_", "sacrum", "hip_", "femur_", "humerus_",
                   "scapula_", "clavicula_", "sternum", "skull")

# totseg labels 22 (prostate) and 21 (urinary_bladder) -> the prostate/pelvis region
_PROSTATE_PELVIS_NAMES = frozenset({"prostate", "urinary_bladder"})

# totseg v2 total has NO lymph-node class, so "nodal" only ever comes from explicit nodal
# annotations (site strings), never from an organ label
_NODAL_NAMES = frozenset({"lymph_node", "lymph_nodes", "nodal"})


def _region_of_organ(organ: str) -> str:
    """Map one organ/site name to a dissemination region (one of ``REGIONS``).

    Args:
        organ: totseg v2 total organ name (data_meta/totseg_v2_total_labels.json), a
            region name already, or a free-text site string.
    Returns:
        "bone" for skeletal names (prefix match on ``_BONE_NAME_KEYS``),
        "prostate_pelvis" for prostate/urinary_bladder, "nodal" for explicit nodal
        names, "visceral" for every other totseg organ (lung lobes, liver, spleen,
        kidneys, GI, brain, ...) and for unrecognised soft-tissue strings — the
        report verbalises dissemination by region, not by 117 raw labels.
    """
    name = str(organ).strip().lower()
    if name in REGIONS:
        return name  # already a region name
    if name.startswith(_BONE_NAME_KEYS):
        return "bone"
    if name in _PROSTATE_PELVIS_NAMES:
        return "prostate_pelvis"
    if name in _NODAL_NAMES:
        return "nodal"
    return "visceral"  # any other organ / soft tissue counts as visceral


def _vol_col(df: pd.DataFrame) -> str | None:
    """Volume column of a lesion/feature table: ``vol_ml`` preferred, ``volume_ml`` (petct.features.lesion_table) accepted."""
    for c in ("vol_ml", "volume_ml"):  # first match wins
        if c in df.columns:
            return c
    return None


def _r(x, nd: int):
    """Round a number to ``nd`` decimals for the report table; non-finite/missing -> None.

    WHY: strict JSON has no NaN token, and PET-NumFact checks the exact rounded strings
    (SUV 1 dp, mL 1 dp, mm 0 dp), so rounding happens here once, in one place.

    Args:
        x: number or None (missing column).
        nd: decimals to keep (1 for SUV/mL, 0 for mm).
    Returns:
        ``round(float(x), nd)``, or None when x is missing or not finite.
    """
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None  # missing column -> None, never a crash in report building
    if not np.isfinite(v):
        return None  # NaN/inf are not valid strict JSON -> None
    return round(v, nd)


def _r_mm(x) -> int | None:
    """Round a distance in mm to 0 decimals (int) — the report's mm rounding rule."""
    v = _r(x, 0)
    return None if v is None else int(v)


def tlg(suvmean: float, mtv_ml: float) -> float:
    """Total lesion glycolysis in the g·mL convention: TLG = SUVmean x MTV.

    Args:
        suvmean: mean SUV of the lesion in SUVbw g/mL.
        mtv_ml: metabolic tumour volume in mL.
    Returns:
        TLG in g·mL (SUVbw g/mL * mL) as float.
    """
    return float(suvmean) * float(mtv_ml)  # g/mL * mL = g·mL convention


def dmax_mm(lesion_labels: np.ndarray, spacing_mm: tuple[float, float, float]) -> float:
    """Largest Euclidean distance between lesion centroids, in mm.

    WHY: Dmax is a dissemination descriptor established in lymphoma (Cottereau et al.,
    J Nucl Med 2020); the report states it in mm so PET-NumFact can check the number.

    Args:
        lesion_labels: integer array, 0 = background, ids 1..n = lesions (any non-zero
            voxel counts as lesion, same convention as ``petct.features.label_lesions``).
        spacing_mm: voxel size ``(sx, sy, sz)`` in mm, one entry per numpy axis (x, y, z).
    Returns:
        Max over all lesion pairs of the Euclidean centroid distance in mm (centroid in
        voxel index, scaled per axis by the spacing); 0.0 if fewer than 2 lesions.
    """
    labels = np.asarray(lesion_labels)
    ids = [int(v) for v in np.unique(labels) if v != 0]  # np.unique is sorted -> deterministic
    if len(ids) < 2:
        return 0.0  # a single lesion has no inter-lesion distance by definition
    spacing = np.asarray(spacing_mm, dtype=float)  # mm per numpy axis
    # center_of_mass = mean voxel index per axis; scaling per axis converts to mm
    cent_mm = np.array([ndimage.center_of_mass(labels == i) for i in ids]) * spacing
    return float(pdist(cent_mm).max())  # all pairwise centroid distances, mm


def heterogeneity_score(features_df: pd.DataFrame,
                        stable_features: tuple[str, ...] = DEFAULT_STABLE_FEATURES) -> pd.Series:
    """Tertile heterogeneity label per lesion: "low" / "medium" / "high" (or "n/a").

    WHY: an LLM can verbalise a tertile, not raw texture values — the report table
    carries this label and MedGemma never sees uncalibrated entropy numbers.

    Args:
        features_df: one row per lesion; must contain a volume column ("vol_ml" or
            "volume_ml", in mL) and one column per name in ``stable_features`` (radiomics
            values in their native units, e.g. ``original_firstorder_Entropy``).
        stable_features: radiomics feature names to z-score across the cohort (rows =
            lesions); default is DEFAULT_STABLE_FEATURES.
    Returns:
        pd.Series of str indexed like ``features_df`` (name "heterogeneity"): each
        stable feature is z-scored across the cohort (cohort mean, sample std ddof=1;
        a cohort-constant feature contributes z = 0), the row score is the mean of the
        lesion's z-scores (NaN features skipped), and the cohort tertiles (33rd / 67th
        percentile of the score) map to "low" (score <= q33), "medium" (strictly between)
        and "high" (score >= q67); ties at a boundary go to the lower band. Lesions with
        volume < 1 mL (MIN_HETEROGENEITY_ML) or with all stable features NaN are "n/a".
    Raises:
        ValueError: ``features_df`` has no volume column ("vol_ml"/"volume_ml").
    """
    vol_col = _vol_col(features_df)
    if vol_col is None:
        raise ValueError("heterogeneity_score: features_df needs a 'vol_ml' (or 'volume_ml') column in mL")
    feats = [f for f in stable_features if f in features_df.columns]
    if not feats:
        log.warning("heterogeneity_score: none of %s present in features_df -> all 'n/a'", stable_features)
        return pd.Series("n/a", index=features_df.index, name="heterogeneity")
    X = features_df[feats].astype(float)  # native radiomics units; rows = lesions of the cohort
    z = pd.DataFrame(index=X.index, columns=X.columns, dtype=float)
    for f in X.columns:
        col = X[f]
        m, s = col.mean(), col.std(ddof=1)  # skipna: cohort mean and sample std of this feature
        if not np.isfinite(s) or s == 0.0:
            # constant (or all-NaN) feature carries no heterogeneity signal: z = 0 where the value exists
            z[f] = np.where(col.notna(), 0.0, np.nan)
        else:
            z[f] = (col - m) / s  # NaN stays NaN -> skipped by the row mean below
    score = z.mean(axis=1)  # skipna: mean of the lesion's z-scores; NaN when all features are NaN
    vol = pd.to_numeric(features_df[vol_col], errors="coerce")  # mL
    eligible = (vol >= MIN_HETEROGENEITY_ML) & score.notna()  # >= 1 mL AND at least one valid feature
    out = pd.Series("n/a", index=features_df.index, name="heterogeneity")
    if not eligible.any():
        return out
    s = score[eligible]
    q1, q2 = np.quantile(s.to_numpy(dtype=float), [1.0 / 3.0, 2.0 / 3.0])  # cohort tertiles
    labels = np.where(s <= q1, "low", np.where(s >= q2, "high", "medium"))  # ties -> lower band
    out.loc[eligible] = labels
    return out


def disease_pattern(n_lesions_by_region: dict[str, int]) -> dict:
    """Classify the dissemination pattern from lesion counts per organ/region.

    Args:
        n_lesions_by_region: mapping organ name (totseg v2 name from
            data_meta/totseg_v2_total_labels.json) or one of ``REGIONS`` -> lesion count
            (unitless); keys are mapped through ``_region_of_organ``.
    Returns:
        Dict {"pattern": "none" (0 lesions) | "oligometastatic (<=5)" (1..5 lesions) |
        "disseminated (>5)" (>5 lesions), "n_lesions": total count (unitless),
        "regions": {region: count}} with all four REGIONS keys always present (0 when
        absent).
    """
    regions = {r: 0 for r in REGIONS}  # every region present, 0 when no lesion falls in it
    for key, n in (n_lesions_by_region or {}).items():
        regions[_region_of_organ(key)] += int(n)  # organ names -> regions; unknown -> visceral
    total = int(sum(regions.values()))
    if total == 0:
        pattern = "none"
    elif total <= 5:
        pattern = "oligometastatic (<=5)"
    else:
        pattern = "disseminated (>5)"
    return {"pattern": pattern, "n_lesions": total, "regions": regions}


def liver_ratio(suvmax: float, liver_suvmean: float) -> tuple[float, str]:
    """SUVmax / liver SUVmean (unitless) plus the word the report uses.

    Args:
        suvmax: lesion SUVmax in SUVbw g/mL.
        liver_suvmean: liver SUVmean in SUVbw g/mL (PERCIST-style liver reference).
    Returns:
        ``(ratio, word)``: ratio = suvmax / liver_suvmean (unitless, SUVbw/SUVbw);
        word is "above liver" when suvmax > liver_suvmean, else "below or equal to
        liver" (the VISION criterion fails at SUVmax <= liver SUVmean). When
        liver_suvmean is NaN (no liver mask) returns ``(nan, "unknown")`` and logs a
        warning.
    """
    suvmax = float(suvmax)
    liver_suvmean = float(liver_suvmean)
    if not np.isfinite(liver_suvmean):
        log.warning("liver_ratio: liver_suvmean NaN -> ratio NaN, word 'unknown'")
        return float("nan"), "unknown"
    ratio = suvmax / liver_suvmean  # unitless
    # strictly above the liver reference -> "above liver"; equal or below -> the other word
    return ratio, ("above liver" if suvmax > liver_suvmean else "below or equal to liver")


def _axes_mm(row: pd.Series) -> tuple[float | None, float | None]:
    """Long/short axis of one lesion row in mm.

    Args:
        row: one lesion row (pd.Series) with either "long_axis_mm"/"short_axis_mm"
            (mm) or the "bbox_extent_mm_x/y/z" columns (mm, petct.features.lesion_table).
    Returns:
        (long_axis_mm, short_axis_mm): the explicit columns when present, else the
        max / min of the bbox extents (long = largest extent, short = smallest);
        (None, None) when neither is available.
    """
    if "long_axis_mm" in row.index and "short_axis_mm" in row.index:
        return row["long_axis_mm"], row["short_axis_mm"]
    bbox = [row[c] for c in ("bbox_extent_mm_x", "bbox_extent_mm_y", "bbox_extent_mm_z") if c in row.index]
    if bbox:
        vals = [float(v) for v in bbox]  # mm per axis
        return max(vals), min(vals)  # long axis = largest bbox extent, short = smallest
    return None, None


def build_report_table(lesions_df: pd.DataFrame, patient_row, trace) -> dict:
    """Assemble the JSON-serialisable interpretable table MedGemma will see.

    Args:
        lesions_df: one row per lesion. Required: "suv_max" (SUVbw g/mL). Expected:
            "suv_peak" (SUVbw g/mL), a volume column "vol_ml"/"volume_ml" (mL), and
            optionally "tracer" ("PSMA"/"FDG"), "lesion_id", "organ" (totseg v2 name),
            "site" (str), "long_axis_mm"/"short_axis_mm" (mm) or "bbox_extent_mm_x/y/z"
            (mm), "centroid_x/y/z_mm" (mm), "tlg" (g·mL), and the DEFAULT_STABLE_FEATURES
            columns (radiomics units) for the heterogeneity label.
        patient_row: dict or pd.Series with patient-level keys (all optional):
            "psma_suvmax", "fdg_suvmax", "psma_suvpeak", "fdg_suvpeak" (SUVbw g/mL),
            "psma_ttb_ml", "fdg_ttb_ml" (mL), "tlg_total" (g·mL; else summed from the
            lesion rows), "dmax_mm" (mm; else computed from the lesion centroids),
            "liver_suvmean" (SUVbw g/mL), "discordant_ml_m10" or "fdg_psma_neg_ml"
            (FDG+/PSMA- volume, mL), "discordant_sites" or "fdg_psma_neg_sites"
            (list of str, or a ";"-joined string).
        trace: eligibility trace (list of rule dicts from ``petct.eligibility.evaluate``);
            passed through UNCHANGED so the report's decision can be checked against it.
    Returns:
        Dict {"patient": {...}, "lesions": [...], "trace": trace}, JSON-serialisable
        (``json.dumps(..., allow_nan=False)`` succeeds; non-finite numbers become None).
        "patient" holds PSMA/FDG SUVmax and SUVpeak, PSMA/FDG TTB, TLG total, Dmax,
        the ``disease_pattern`` dict, liver SUVmean and the FDG+/PSMA- volume + sites.
        "lesions" holds the top 10 lesions by SUVmax (stable sort, deterministic on
        ties) with tracer, lesion_id, site, organ, SUVmax, SUVpeak, vol_ml, long/short
        axis mm, the liver-ratio word and the heterogeneity label.
        Rounding contract — these exact numbers are what PET-NumFact checks: SUV values
        1 decimal, volumes in mL (incl. TLG) 1 decimal, distances in mm 0 decimals (int).
    """
    prow = patient_row if hasattr(patient_row, "get") else dict(patient_row)

    def pget(*names, default=None):
        """First present key among the aliases (dict or Series .get)."""
        for n in names:
            v = prow.get(n, None)
            if v is not None:
                return v
        return default

    vol_col = _vol_col(lesions_df)
    liver_suvmean = pget("liver_suvmean", default=float("nan"))  # SUVbw g/mL

    # --- patient summary ---------------------------------------------------
    tlg_total = pget("tlg_total")
    if tlg_total is None and "tlg" in lesions_df.columns:
        tlg_total = float(pd.to_numeric(lesions_df["tlg"], errors="coerce").sum())  # g·mL from lesion rows
    dmax = pget("dmax_mm")
    if dmax is None and len(lesions_df) >= 2 and all(
            c in lesions_df.columns for c in ("centroid_x_mm", "centroid_y_mm", "centroid_z_mm")):
        cent = lesions_df[["centroid_x_mm", "centroid_y_mm", "centroid_z_mm"]].to_numpy(dtype=float)  # mm
        dmax = float(pdist(cent).max())  # largest inter-lesion centroid distance, mm
    if "organ" in lesions_df.columns:
        n_by_region = lesions_df["organ"].value_counts().to_dict()  # {organ name: lesion count}
    else:
        log.warning("build_report_table: no 'organ' column -> pattern from the lesion count only")
        n_by_region = {"visceral": len(lesions_df)} if len(lesions_df) else {}
    pattern = disease_pattern(n_by_region)
    sites = pget("discordant_sites", "fdg_psma_neg_sites", default=[])
    if isinstance(sites, str):
        sites = [s for s in sites.split(";") if s]  # tolerate a ";"-joined string
    patient = {
        "psma_suvmax": _r(pget("psma_suvmax"), 1),  # SUV -> 1 dp
        "fdg_suvmax": _r(pget("fdg_suvmax"), 1),
        "psma_suvpeak": _r(pget("psma_suvpeak", "psma_suv_peak"), 1),
        "fdg_suvpeak": _r(pget("fdg_suvpeak", "fdg_suv_peak"), 1),
        "psma_ttb_ml": _r(pget("psma_ttb_ml"), 1),  # mL -> 1 dp
        "fdg_ttb_ml": _r(pget("fdg_ttb_ml"), 1),
        "tlg_total": _r(tlg_total, 1),  # g·mL, reported like the mL volumes -> 1 dp
        "dmax_mm": _r_mm(dmax),  # mm -> 0 dp (int)
        "liver_suvmean": _r(liver_suvmean, 1),
        "fdg_psma_neg_ml": _r(pget("discordant_ml_m10", "fdg_psma_neg_ml"), 1),  # mL -> 1 dp
        "fdg_psma_neg_sites": [str(s) for s in (sites or [])],
        "disease_pattern": pattern,
    }

    # --- top-10 lesions by SUVmax -------------------------------------------
    if vol_col is not None and any(f in lesions_df.columns for f in DEFAULT_STABLE_FEATURES):
        het = heterogeneity_score(lesions_df, DEFAULT_STABLE_FEATURES)  # cohort = this table's lesions
    else:
        if vol_col is None:
            log.warning("build_report_table: no vol_ml/volume_ml column -> heterogeneity 'n/a'")
        het = pd.Series("n/a", index=lesions_df.index, name="heterogeneity")
    top = lesions_df.sort_values("suv_max", ascending=False, kind="stable").head(10)  # stable -> deterministic ties
    lesions_out = []
    for _, row in top.iterrows():
        long_mm, short_mm = _axes_mm(row)
        _, word = liver_ratio(float(row["suv_max"]), liver_suvmean)  # word goes into the report
        lesions_out.append({
            "tracer": str(row["tracer"]) if "tracer" in lesions_df.columns else None,
            "lesion_id": int(row["lesion_id"]) if "lesion_id" in lesions_df.columns else None,
            "site": str(row["site"]) if "site" in lesions_df.columns and pd.notna(row.get("site")) else None,
            "organ": str(row["organ"]) if "organ" in lesions_df.columns else None,
            "suv_max": _r(row["suv_max"], 1),  # SUV -> 1 dp
            "suv_peak": _r(row.get("suv_peak"), 1),
            "vol_ml": _r(row.get(vol_col) if vol_col else None, 1),  # mL -> 1 dp
            "long_axis_mm": _r_mm(long_mm),  # mm -> 0 dp
            "short_axis_mm": _r_mm(short_mm),
            "liver_ratio": word,  # "above liver" / "below or equal to liver" / "unknown"
            "heterogeneity": str(het.loc[row.name]),
        })
    return {"patient": patient, "lesions": lesions_out, "trace": trace}  # trace unchanged
