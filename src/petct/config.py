"""Pipeline settings: one place for paths and tunable parameters (configs/pipeline.yaml).

The built-in DEFAULTS below are the settings of the published run. ``configs/pipeline.yaml`` repeats them so they
can be read and edited without touching code; values in the YAML file override the defaults key by key, so a partial
file (or no file at all) still gives a complete configuration. Set the environment variable ``PETCT_CONFIG`` to use
another YAML file.

Units follow AGENTS.md: volumes in mL, distances in mm, PET values in SUVbw (g/mL).

Usage::

    from petct.config import load_config, cfg_get
    cfg = load_config()                      # nested dict
    margin = cfg_get("registration.margin_mm")  # 10
"""
from __future__ import annotations

import copy  # callers get their own copy, so editing it cannot change the cached settings
import os  # PETCT_CONFIG override
from pathlib import Path  # locate the repository's configs/ folder

import yaml  # already a project dependency (requirements.txt: pyyaml)

from petct.runlog import get_logger

log = get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]  # src/petct/config.py -> repository root
DEFAULT_PATH = REPO_ROOT / "configs" / "pipeline.yaml"  # shipped settings file

# Settings of the published run. Keep these equal to configs/pipeline.yaml (tests/test_config.py checks it).
DEFAULTS: dict = {
    "rules_version": "2.1",  # eligibility rules version (the rules are code: petct.eligibility.RULES_VERSION)
    "seed": 42,  # default seed (AGENTS.md rule 7)
    "paths": {
        "drive_sync": "drive_sync",  # local mirror of derived outputs (git-ignored)
        "eval_dir": "drive_sync/eval",  # measurement tables
        "cases_dir": "drive_sync/cases",  # case files, pipeline output, MedGemma inputs and reports
        "mips_dir": "drive_sync/mips",  # 2D projection PNGs for MedGemma
        "docs_dir": "docs",  # result tables
        "pred_dir_default": "gdrive:autopet_project/preds/deep_psma",  # rclone remote of the published predictions
    },
    "data": {
        "deep_psma_zenodo_record": 15281784,  # DEEP-PSMA on Zenodo
        "lesiontracer_zenodo_record": 14007247,  # LesionTracer weights on Zenodo
        "n_patients": 100,  # train_0001 ... train_0100
    },
    "harmonisation": {
        "dilate_mm": 7.0,  # widening of the model mask before the SUV threshold (mm)
        "suv_threshold_source": "threshold.json",  # per-scan DEEP-PSMA SUV threshold file
    },
    "registration": {
        "margin_mm": 10,  # main FDG+/PSMA- registration tolerance (mm)
        "margins_sensitivity_mm": [5, 10, 15],  # sensitivity margins (mm)
    },
    "eligibility": {
        "discordant_ml_cut": 1.0,  # FDG+/PSMA- cut-off (mL)
        "discordant_ml_cuts_sensitivity": [0.5, 1.0, 5.0],  # sensitivity cut-offs (mL)
        "measurable_ml": 0.5,  # smallest measurable PSMA lesion (mL)
    },
    "qc": {
        "unexplained_min_ml": 5.0,  # minimum unexplained uptake volume for a flag (mL)
        "unexplained_frac": 0.25,  # minimum unexplained share of the model volume for a flag
        "unexplained_normal_widen_mm": 10.0,  # widening of normal organs (mm)
        "unexplained_model_widen_mm": 5.0,  # widening of the model outline (mm)
        "seg_failure_missed_pct": 25.0,  # evaluation: % expert volume missed that counts as a failure
    },
    "medgemma": {
        "reports_pipeline": "drive_sync/cases/reports_pipeline_26b.jsonl",  # full reports (prompt 4.0)
        "reports_arms": "drive_sync/cases/reports_qcarms_26b.jsonl",  # decision arms M1-M3 (prompt 4.1)
    },
}

_CACHE: dict[str, dict] = {}  # resolved file path -> merged settings, so each file is parsed once per process


def _merge(base: dict, override: dict) -> dict:
    """Recursively overlay ``override`` on ``base`` and return a new dict.

    Args:
        base: default settings (not modified).
        override: settings read from YAML; nested dicts are merged key by key, other values replace.
    Returns:
        Merged dict.
    """
    out = copy.deepcopy(base)  # never mutate DEFAULTS
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)  # nested block: merge, so a partial block keeps the other defaults
        else:
            out[k] = copy.deepcopy(v)  # scalar or list: the file wins
    return out


def load_config(path: str | os.PathLike | None = None) -> dict:
    """Return the pipeline settings: DEFAULTS overlaid with the YAML file.

    Args:
        path: YAML file to read. None -> ``$PETCT_CONFIG`` if set, otherwise ``configs/pipeline.yaml``.
            A missing file is not an error: the defaults (published settings) are returned and a warning is logged.
    Returns:
        Nested dict (a fresh copy on every call; units as documented in configs/pipeline.yaml).
    Raises:
        yaml.YAMLError: the file exists but is not valid YAML.
        TypeError: the file's top level is not a mapping.
    """
    p = Path(path or os.environ.get("PETCT_CONFIG") or DEFAULT_PATH).resolve()  # explicit > environment > shipped file
    key = str(p)  # cache key
    if key not in _CACHE:
        if p.exists():
            data = yaml.safe_load(p.read_text()) or {}  # empty file -> no overrides
            if not isinstance(data, dict):
                raise TypeError(f"{p}: top level must be a mapping, got {type(data).__name__}")
            _CACHE[key] = _merge(DEFAULTS, data)  # file values override the defaults
        else:
            log.warning("config file %s not found; using built-in defaults (published settings)", p)
            _CACHE[key] = copy.deepcopy(DEFAULTS)  # still a complete configuration
    return copy.deepcopy(_CACHE[key])  # callers may edit their copy freely


def cfg_get(dotted: str, path: str | os.PathLike | None = None):
    """Return one setting by dotted key, e.g. ``cfg_get("qc.unexplained_min_ml")`` -> 5.0.

    Args:
        dotted: keys joined by dots, from the top level down.
        path: optional YAML file, as in load_config.
    Returns:
        The value (scalar, list or dict).
    Raises:
        KeyError: a key on the path does not exist (typos fail loudly instead of returning None).
    """
    node = load_config(path)  # merged settings
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"unknown setting '{dotted}' (missing '{part}')")
        node = node[part]  # descend one level
    return node
