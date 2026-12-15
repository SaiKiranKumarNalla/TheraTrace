"""Tests for scripts/evaluation/margin_auc.py on small synthetic records (no imaging data)."""
import importlib.util  # load the script as a module (scripts/ is not a package)
import pathlib  # path to the script

import numpy as np  # synthetic score arrays

_spec = importlib.util.spec_from_file_location(
    "margin_auc", pathlib.Path(__file__).resolve().parents[1] / "scripts/evaluation/margin_auc.py")
ma = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ma)  # import once for all tests


def test_auc_perfect_and_chance():
    """AUC is 1 when every positive outranks every negative, 0.5 for identical scores, NaN with one class."""
    t = np.array([True, True, False, False])
    assert ma.auc(np.array([3.0, 2.0, 1.0, 0.0]), t) == 1.0  # perfect separation
    assert ma.auc(np.zeros(4), t) == 0.5  # all ties count one half
    assert np.isnan(ma.auc(np.ones(2), np.array([True, True])))  # no negatives -> undefined


def test_distances_values():
    """Distances are relative to each cut-off: FDG 1.5 mL -> 0.5; faintest lesion 2x liver -> 1; TheraP takes the min."""
    meas = {"discordant_ml_m10": 1.5, "liver_suvmean": 5.0, "psma_suvmax": 30.0}  # SUV g/mL, volume mL
    les = [{"suv_max": 30.0, "vol_ml": 5.0, "long_axis_mm": 20.0},  # target, 3x the 10 cut-off
           {"suv_max": 10.0, "vol_ml": 2.0, "long_axis_mm": 12.0},  # faintest measurable: 2x liver, exactly 10
           {"suv_max": 1.0, "vol_ml": 0.1, "long_axis_mm": 4.0}]  # not measurable: ignored
    d = ma.distances(meas, les)
    assert abs(d["FDG_screen"] - 0.5) < 1e-9
    assert abs(d["VISION"] - 1.0) < 1e-9
    assert d["TheraP"] == 0.0  # faintest target sits exactly on SUVmax 10
    assert d["any"] == 0.0


def test_distances_missing_is_zero():
    """Missing FDG volume, liver or measurable lesions give distance 0 (ranked first for review)."""
    d = ma.distances({"discordant_ml_m10": None, "liver_suvmean": float("nan"), "psma_suvmax": None}, [])
    assert d == {"TheraP": 0.0, "VISION": 0.0, "FDG_screen": 0.0, "any": 0.0}


def test_operating_point_reaches_sensitivity():
    """The chosen cut-off flags the fewest patients that still reach the requested sensitivity."""
    dist = np.array([0.1, 0.2, 0.3, 0.9, 1.0])
    t = np.array([True, True, False, True, False])
    o = ma.operating_point(dist, t, min_sens=0.6)  # 2 of 3 positives needed
    assert o["cutoff"] == 0.2 and o["flagged"] == 2 and o["sensitivity"] >= 0.6
