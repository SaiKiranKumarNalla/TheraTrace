"""Tests for petct.report_features on synthetic inputs only (AGENTS.md rule 6: no raw data on the Mac).

All inputs are small hand-built dicts/DataFrames/arrays: SUV in SUVbw g/mL, volumes in mL,
distances in mm (AGENTS.md rule 8). Each test's docstring states the claim it checks.
"""
from __future__ import annotations

import json  # strict JSON round-trip of the report table

import numpy as np  # synthetic label arrays
import pandas as pd  # synthetic lesion/feature tables
import pytest  # approx / raises

from petct.report_features import (DEFAULT_STABLE_FEATURES, build_report_table, disease_pattern,
                                   dmax_mm, heterogeneity_score, liver_ratio, tlg)

SPACING = (2.0, 2.0, 2.0)  # mm, isotropic test grid


def _two_cube_labels(shape=(20, 20, 20)) -> np.ndarray:
    """Label array with two 26-disconnected cubes: label 1 at [2:5)^3, label 2 at [10:14)^3."""
    labels = np.zeros(shape, dtype=np.int32)
    labels[2:5, 2:5, 2:5] = 1  # centroid voxel index (3, 3, 3)
    labels[10:14, 10:14, 10:14] = 2  # 4^3 cube, centroid voxel index (11.5, 11.5, 11.5)
    return labels


def test_tlg_arithmetic_g_ml_convention():
    """Claim: tlg(suvmean, mtv_ml) == suvmean * mtv_ml in the g·mL convention — tlg(4.0 SUVbw g/mL, 2.5 mL) == 10.0 g·mL and tlg(2.5, 0.0) == 0.0."""
    assert tlg(4.0, 2.5) == pytest.approx(10.0)  # g/mL * mL
    assert tlg(2.5, 0.0) == 0.0
    assert isinstance(tlg(4, 2.5), float)  # plain float, JSON-serialisable


def test_dmax_two_known_centroids_and_single_lesion():
    """Claim: dmax_mm of two cubes with centroids at voxel index (3,3,3) and (11.5,11.5,11.5) equals 8.5*sqrt(3) voxels * spacing per axis — at 2 mm isotropic 17*sqrt(3) ~ 29.44 mm; at anisotropic spacing (2,4,1) mm it is sqrt(17^2 + 34^2 + 8.5^2) mm; a single-lesion label array gives 0.0."""
    labels = _two_cube_labels()
    assert dmax_mm(labels, SPACING) == pytest.approx(8.5 * 2.0 * np.sqrt(3.0))  # 17*sqrt(3) mm
    sp = (2.0, 4.0, 1.0)  # mm per numpy axis — anisotropy must be respected per axis
    expected = np.sqrt((8.5 * 2.0) ** 2 + (8.5 * 4.0) ** 2 + (8.5 * 1.0) ** 2)
    assert dmax_mm(labels, sp) == pytest.approx(expected)
    one = np.zeros((20, 20, 20), dtype=np.int32)
    one[2:5, 2:5, 2:5] = 1
    assert dmax_mm(one, SPACING) == 0.0  # < 2 lesions -> 0
    assert dmax_mm(np.zeros((5, 5, 5), dtype=np.int32), SPACING) == 0.0  # empty -> 0


def test_disease_pattern_thresholds_and_region_mapping():
    """Claim: disease_pattern returns "none" for 0 lesions, "oligometastatic (<=5)" for 1..5 and "disseminated (>5)" for >5; totseg v2 organ names map to regions — vertebrae_L3 -> bone, liver -> visceral, prostate/urinary_bladder -> prostate_pelvis, lymph_node -> nodal — so {vertebrae_L3: 2, liver: 1, prostate: 1, urinary_bladder: 1, lymph_node: 1} gives regions bone 2 / visceral 1 / prostate_pelvis 2 / nodal 1, n_lesions 6 -> "disseminated (>5)"; a bare region key {"bone": 5} is accepted directly -> "oligometastatic (<=5)"."""
    assert disease_pattern({})["pattern"] == "none"
    assert disease_pattern({})["n_lesions"] == 0
    assert disease_pattern({"liver": 1})["pattern"] == "oligometastatic (<=5)"
    assert disease_pattern({"bone": 5})["pattern"] == "oligometastatic (<=5)"
    out = disease_pattern({"vertebrae_L3": 2, "liver": 1, "prostate": 1, "urinary_bladder": 1, "lymph_node": 1})
    assert out["regions"] == {"bone": 2, "nodal": 1, "visceral": 1, "prostate_pelvis": 2}
    assert out["n_lesions"] == 6
    assert out["pattern"] == "disseminated (>5)"
    assert disease_pattern({"bone": 6})["pattern"] == "disseminated (>5)"
    assert set(disease_pattern({}).keys()) == {"pattern", "n_lesions", "regions"}


def test_heterogeneity_tertile_labels_and_na_rules():
    """Claim: with one stable feature (values 1..6, all lesions >= 1 mL) the cohort z-score tertiles label the two lowest "low", the middle two "medium" and the two highest "high"; a lesion with vol_ml 0.5 < 1 mL is "n/a" even with an extreme feature value, and a lesion with all features NaN is "n/a"; with the DEFAULT_STABLE_FEATURES columns all equal to 1..6 the mean-of-z equals z, giving the same tertile labels."""
    df = pd.DataFrame({"vol_ml": [2.0] * 6 + [0.5, 3.0],
                       "original_firstorder_Entropy": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 99.0, np.nan]})
    het = heterogeneity_score(df, stable_features=("original_firstorder_Entropy",))
    assert het.tolist() == ["low", "low", "medium", "medium", "high", "high", "n/a", "n/a"]
    assert het.name == "heterogeneity"
    # default features: three identical columns -> mean of z == z -> same tertiles
    vals = np.arange(1.0, 7.0)
    df2 = pd.DataFrame({"vol_ml": [2.0] * 6,
                        **{f: vals for f in DEFAULT_STABLE_FEATURES}})
    assert heterogeneity_score(df2).tolist() == ["low", "low", "medium", "medium", "high", "high"]


def test_heterogeneity_requires_volume_column():
    """Claim: heterogeneity_score raises ValueError when the table has neither a vol_ml nor a volume_ml column."""
    with pytest.raises(ValueError):
        heterogeneity_score(pd.DataFrame({"original_firstorder_Entropy": [1.0, 2.0]}))


def test_liver_ratio_word_rules():
    """Claim: liver_ratio(8.0, 2.5) == (3.2, "above liver"), liver_ratio(2.5, 2.5) == (1.0, "below or equal to liver") (strictly above required), liver_ratio(1.0, 2.5)[1] == "below or equal to liver", and a NaN liver reference gives (nan, "unknown")."""
    ratio, word = liver_ratio(8.0, 2.5)
    assert ratio == pytest.approx(3.2)  # unitless SUVbw/SUVbw
    assert word == "above liver"
    assert liver_ratio(2.5, 2.5) == (1.0, "below or equal to liver")  # equal -> not above
    assert liver_ratio(1.0, 2.5)[1] == "below or equal to liver"
    r_nan, w_nan = liver_ratio(8.0, float("nan"))
    assert np.isnan(r_nan) and w_nan == "unknown"


def _lesions_df(n: int = 12) -> pd.DataFrame:
    """Synthetic 12-lesion table: distinct SUVmax (2 dp), vol_ml (2 dp), bbox extents, organs, entropy features 1..12."""
    rows = []
    for i in range(1, n + 1):
        rows.append({
            "tracer": "PSMA" if i % 2 else "FDG",
            "lesion_id": i,
            "site": f"site_{i}",
            "organ": "vertebrae_L3" if i <= 6 else "liver",  # 6 bone + 6 visceral -> disseminated
            "suv_max": 10.0 + i * 1.11,  # 11.11 .. 23.32, strictly increasing
            "suv_peak": 9.0 + i * 1.11,
            "vol_ml": 1.0 + i * 0.37,  # 1.37 .. 5.44 mL
            "tlg": (1.0 + i * 0.37) * (10.0 + i * 1.11),
            "bbox_extent_mm_x": 7.6, "bbox_extent_mm_y": 3.2, "bbox_extent_mm_z": 5.5,
            "original_firstorder_Entropy": float(i),
            "original_glcm_JointEntropy": float(i),
            "original_glszm_ZoneEntropy": float(i),
        })
    return pd.DataFrame(rows)


def test_build_report_table_rounding_top10_json_roundtrip():
    """Claim: build_report_table returns {"patient", "lesions", "trace"} where trace is the SAME object (unchanged); only the top 10 of 12 lesions by SUVmax appear; rounding is SUV 1 dp / mL 1 dp / mm 0 dp int (suv_max 23.32 -> 23.3, vol_ml 5.44 -> 5.4, bbox long axis 7.6 mm -> 8 and short 3.2 mm -> 3, psma_suvmax 25.67 -> 25.7, psma_ttb_ml 123.44 -> 123.4, dmax 29.44 -> 29 int, discordant 1.26 -> 1.3); tlg_total is summed from the lesion tlg column when the patient row lacks it; the patient summary carries the disease pattern (6 bone + 6 liver -> disseminated, regions bone 6 / visceral 6); each lesion carries the liver-ratio word and a heterogeneity label (entropy 1..12 -> 4 low / 4 medium / 4 high, entropy 12 = "high"); and the whole dict survives json.dumps(allow_nan=False) + json.loads unchanged (strict-JSON round-trip, NaN -> None)."""
    lesions = _lesions_df(12)
    patient_row = {
        "psma_suvmax": 25.67, "fdg_suvmax": 12.34,
        "psma_suvpeak": 20.11, "fdg_suvpeak": 10.06,
        "psma_ttb_ml": 123.44, "fdg_ttb_ml": 45.67,
        "dmax_mm": 29.44, "liver_suvmean": 2.34,
        "discordant_ml_m10": 1.26, "discordant_sites": ["left iliac node", "para-aortic"],
    }
    trace = [{"rule": "TheraP", "decision": "eligible", "criteria": []}]  # stand-in eligibility trace
    out = build_report_table(lesions, patient_row, trace)
    assert out["trace"] is trace  # eligibility trace passed through unchanged
    assert set(out.keys()) == {"patient", "lesions", "trace"}
    p = out["patient"]
    assert p["psma_suvmax"] == 25.7 and p["fdg_suvmax"] == 12.3  # SUV 1 dp
    assert p["psma_suvpeak"] == 20.1 and p["fdg_suvpeak"] == 10.1
    assert p["psma_ttb_ml"] == 123.4 and p["fdg_ttb_ml"] == 45.7  # mL 1 dp
    assert p["dmax_mm"] == 29 and isinstance(p["dmax_mm"], int)  # mm 0 dp
    assert p["liver_suvmean"] == 2.3
    assert p["fdg_psma_neg_ml"] == 1.3 and p["fdg_psma_neg_sites"] == ["left iliac node", "para-aortic"]
    assert p["tlg_total"] == round(float(lesions["tlg"].sum()), 1)  # summed from lesion rows
    assert p["disease_pattern"]["pattern"] == "disseminated (>5)"
    assert p["disease_pattern"]["regions"] == {"bone": 6, "nodal": 0, "visceral": 6, "prostate_pelvis": 0}
    assert len(out["lesions"]) == 10  # top 10 of 12 by SUVmax
    top = out["lesions"][0]
    assert top["suv_max"] == 23.3  # 23.32 -> 1 dp; largest SUVmax first
    assert top["lesion_id"] == 12
    assert top["vol_ml"] == 5.4  # 5.44 -> 1 dp
    assert top["long_axis_mm"] == 8 and isinstance(top["long_axis_mm"], int)  # max bbox extent 7.6 mm -> 0 dp
    assert top["short_axis_mm"] == 3  # min bbox extent 3.2 mm
    assert top["liver_ratio"] == "above liver"  # 23.32 > 2.34
    assert top["heterogeneity"] == "high"  # entropy 12 -> top tertile
    assert out["lesions"][-1]["lesion_id"] == 3  # 11th/12th by SUVmax (ids 2, 1) are cut
    het_labels = [l["heterogeneity"] for l in out["lesions"]]
    # cohort tertiles of entropy 1..12: ids 1-4 low, 5-8 medium, 9-12 high; the top-10
    # (ids 3..12) therefore contain 2 low, 4 medium, 4 high
    assert het_labels.count("low") == 2 and het_labels.count("medium") == 4 and het_labels.count("high") == 4
    # strict JSON round-trip: NaN would raise under allow_nan=False
    out2 = json.loads(json.dumps(out, allow_nan=False))
    assert out2 == out


def test_build_report_table_dmax_from_centroids_and_missing_values_become_none():
    """Claim: when the patient row has no dmax_mm but the lesion table has mm centroids, dmax_mm is computed from the centroids (two lesions 30 mm apart on x -> 30, 0 dp int); keys absent from the patient row become None in the patient summary (strict-JSON null), and without stable-feature columns every lesion gets heterogeneity "n/a"."""
    lesions = pd.DataFrame({
        "lesion_id": [1, 2],
        "organ": ["liver", "liver"],
        "suv_max": [5.0, 9.0],
        "suv_peak": [4.5, 8.5],
        "vol_ml": [2.0, 3.0],
        "centroid_x_mm": [0.0, 30.0], "centroid_y_mm": [0.0, 0.0], "centroid_z_mm": [0.0, 0.0],
    })
    out = build_report_table(lesions, {"liver_suvmean": 2.0}, trace=[])
    assert out["patient"]["dmax_mm"] == 30  # computed from centroids, mm -> 0 dp
    assert out["patient"]["psma_suvmax"] is None  # missing key -> None (JSON null), not a crash
    assert out["patient"]["fdg_psma_neg_sites"] == []
    assert out["patient"]["disease_pattern"]["pattern"] == "oligometastatic (<=5)"  # 2 visceral lesions
    assert all(l["heterogeneity"] == "n/a" for l in out["lesions"])  # no stable-feature columns
    assert out["lesions"][0]["liver_ratio"] == "above liver"  # SUVmax 9.0 > liver 2.0
    json.dumps(out, allow_nan=False)  # still strict-JSON serialisable
