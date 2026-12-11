"""Claims for petct.config (configs/pipeline.yaml loader) and the scripts wired to it (no network, no imaging).

The settings file must reproduce the published run exactly: every default equals the value that was hard-coded
before the settings moved to configs/pipeline.yaml (7 mm harmonisation, 10 mm registration margin, 5 mL / 25% QC
rule, rules 2.1, seed 42, DEEP-PSMA Zenodo record 15281784).
"""
from __future__ import annotations

import sys  # make scripts/pipeline importable
from pathlib import Path  # repo paths

import pytest  # fixtures, raises
import yaml  # read the shipped file directly

from petct import config  # module under test
from petct.config import DEFAULTS, cfg_get, load_config

REPO = Path(__file__).resolve().parents[1]  # tests/ sits one level below the repo root


def test_shipped_yaml_equals_builtin_defaults():
    """Claim: configs/pipeline.yaml holds exactly the built-in DEFAULTS, so editing either one without the other is caught."""
    shipped = yaml.safe_load((REPO / "configs" / "pipeline.yaml").read_text())  # raw file, no merging
    assert shipped == DEFAULTS


def test_defaults_equal_previous_hard_coded_values():
    """Claim: the defaults are the published settings that were hard-coded before (no numerical change)."""
    c = load_config(REPO / "configs" / "pipeline.yaml")
    assert c["seed"] == 42  # AGENTS.md rule 7
    assert c["harmonisation"]["dilate_mm"] == 7.0  # discordance_local.harmonise: dilate(pred, 7.0)
    assert c["registration"]["margin_mm"] == 10  # main FDG+/PSMA- margin
    assert c["registration"]["margins_sensitivity_mm"] == [5, 10, 15]
    assert c["eligibility"]["discordant_ml_cut"] == 1.0
    assert c["eligibility"]["discordant_ml_cuts_sensitivity"] == [0.5, 1.0, 5.0]
    assert c["eligibility"]["measurable_ml"] == 0.5
    assert c["qc"]["unexplained_min_ml"] == 5.0 and c["qc"]["unexplained_frac"] == 0.25  # QC rule
    assert c["qc"]["unexplained_normal_widen_mm"] == 10.0 and c["qc"]["unexplained_model_widen_mm"] == 5.0
    assert c["qc"]["seg_failure_missed_pct"] == 25.0
    assert c["data"]["deep_psma_zenodo_record"] == 15281784 and c["data"]["n_patients"] == 100
    assert c["paths"]["pred_dir_default"] == "gdrive:autopet_project/preds/deep_psma"


def test_rules_version_matches_code():
    """Claim: the rules version stated in the settings is the version the eligibility code applies (rules are code)."""
    from petct.eligibility import RULES_VERSION  # the versioned rules engine
    assert cfg_get("rules_version") == RULES_VERSION == "2.1"


def test_pipeline_qc_thresholds_come_from_config():
    """Claim: the QC rule thresholds used by petct.pipeline_qc are the configured 5 mL and 25%."""
    from petct import pipeline_qc  # imports the thresholds at module load
    assert pipeline_qc.UNEXPLAINED_MIN_ML == cfg_get("qc.unexplained_min_ml") == 5.0
    assert pipeline_qc.UNEXPLAINED_FRAC == cfg_get("qc.unexplained_frac") == 0.25


def test_partial_file_overrides_only_its_keys(tmp_path):
    """Claim: a YAML file that sets one nested key changes that key only; every other setting keeps its default."""
    p = tmp_path / "partial.yaml"
    p.write_text("qc:\n  unexplained_min_ml: 3.0\nseed: 7\n")  # two overrides
    c = load_config(p)
    assert c["qc"]["unexplained_min_ml"] == 3.0 and c["seed"] == 7  # overridden
    assert c["qc"]["unexplained_frac"] == 0.25 and c["registration"]["margin_mm"] == 10  # untouched defaults


def test_missing_file_gives_defaults(tmp_path):
    """Claim: a missing settings file is not an error; the published defaults are returned."""
    assert load_config(tmp_path / "absent.yaml") == DEFAULTS


def test_environment_variable_selects_file(tmp_path, monkeypatch):
    """Claim: PETCT_CONFIG points load_config at another file when no path is given."""
    p = tmp_path / "env.yaml"
    p.write_text("registration:\n  margin_mm: 5\n")
    monkeypatch.setenv("PETCT_CONFIG", str(p))  # removed again after the test
    assert cfg_get("registration.margin_mm") == 5


def test_returned_dict_is_a_copy():
    """Claim: editing the returned settings cannot change what the next caller gets (no shared mutable state)."""
    c = load_config()
    c["qc"]["unexplained_min_ml"] = -1.0  # caller's own copy
    assert load_config()["qc"]["unexplained_min_ml"] == 5.0
    assert DEFAULTS["qc"]["unexplained_min_ml"] == 5.0


def test_unknown_key_raises():
    """Claim: a misspelt setting name raises KeyError instead of silently returning None."""
    with pytest.raises(KeyError):
        cfg_get("qc.unexplained_min_mL")


def test_non_mapping_file_raises(tmp_path):
    """Claim: a settings file whose top level is not a mapping is rejected with TypeError."""
    p = tmp_path / "list.yaml"
    p.write_text("- 1\n- 2\n")
    with pytest.raises(TypeError):
        load_config(p)


def test_prediction_source_and_copy_command(monkeypatch):
    """Claim: without PETCT_PRED_DIR the configured rclone remote is read with 'rclone copyto'; with it, a local folder with 'cp'."""
    from petct.stream import pred_copy_cmd, pred_root
    monkeypatch.delenv("PETCT_PRED_DIR", raising=False)
    assert pred_root() == "gdrive:autopet_project/preds/deep_psma" and pred_copy_cmd() == ["rclone", "copyto"]
    monkeypatch.setenv("PETCT_PRED_DIR", "/tmp/preds/")
    assert pred_root() == "/tmp/preds" and pred_copy_cmd() == ["cp"]


def test_local_default_prediction_folder_uses_cp(tmp_path, monkeypatch):
    """Claim: if the configured default is a local folder (no 'remote:' prefix), predictions are copied with 'cp'."""
    p = tmp_path / "local.yaml"
    p.write_text("paths:\n  pred_dir_default: /data/preds\n")
    monkeypatch.delenv("PETCT_PRED_DIR", raising=False)
    monkeypatch.setenv("PETCT_CONFIG", str(p))
    from petct.stream import pred_copy_cmd, pred_root
    assert pred_root() == "/data/preds" and pred_copy_cmd() == ["cp"]


def test_discordance_helpers_unchanged_by_wiring():
    """Claim: the measurement helpers read from the settings give the same Zenodo URLs and 7 mm harmonisation as before."""
    pytest.importorskip("remotezip")  # streaming dependency of the script (requirements.txt)
    pytest.importorskip("SimpleITK")
    sys.path.insert(0, str(REPO / "scripts" / "pipeline"))  # scripts are importable modules for testing
    import discordance_local as dl  # noqa: E402
    assert dl.zip_for(1) == "https://zenodo.org/api/records/15281784/files/0001-0020.zip/content"
    assert dl.zip_for(100) == "https://zenodo.org/api/records/15281784/files/0081-0100.zip/content"
    assert dl.HARM_DILATE_MM == 7.0 and dl.MARGINS_MM == (5, 10, 15)
    assert dl.OUT == "drive_sync/eval/discordance.csv"


@pytest.fixture(autouse=True)
def _fresh_cache():
    """Clear the loader cache around each test so files written in tmp_path are re-read."""
    config._CACHE.clear()
    yield
    config._CACHE.clear()
