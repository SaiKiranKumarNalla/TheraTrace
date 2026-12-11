"""Claims for scripts/evaluation/flip_analysis.py on tiny synthetic frames (no network, no raw data):
each constructed flip gets the documented cause, and bone label ids are derived from the json by name."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "evaluation"))  # scripts are importable modules for testing
sys.path.insert(0, str(REPO / "src"))
import flip_analysis as fa  # noqa: E402


def base_row(patient, organ_dice, **overrides):
    """One synthetic discordance.csv row: all three sources identical unless overridden (no flips by default)."""
    row = dict(patient=patient, organ_dice=organ_dice, psma_liver_suvmean=5.0)
    for src in ("expert", "raw", "harm"):  # identical defaults -> expert == raw == harm
        row.update({f"{src}_psma_suvmax": 30.0, f"{src}_min_lesion_suvmax": 12.0, f"{src}_n_measurable": 3,
                    f"{src}_n_lesions_below_liver": 0, f"{src}_discordant_ml_m5": 0.2,
                    f"{src}_discordant_ml_m10": 0.2, f"{src}_discordant_ml_m15": 0.2})
    row.update(overrides)
    return row


@pytest.fixture
def synth():
    """Five synthetic patients, one per cause, plus the FDG FP-by-organ rows for bone fractions."""
    d = pd.DataFrame([
        base_row("p1", 0.90, expert_discordant_ml_m10=0.94, harm_discordant_ml_m10=1.26),  # bone FP, model > expert
        base_row("p2", 0.90, expert_discordant_ml_m10=2.0, raw_discordant_ml_m10=0.5, harm_discordant_ml_m10=2.0),  # only raw flips -> missed_fdg
        base_row("p3", 0.95, expert_discordant_ml_m10=0.95, harm_discordant_ml_m10=1.05),  # within 20% of 1 mL
        base_row("p4", 0.60, harm_discordant_ml_m10=3.0),  # bad registration, checked first
        base_row("p5", 0.90, expert_psma_suvmax=25.0, harm_psma_suvmax=18.0),  # PSMA SUVmax flip
    ])
    scans = pd.DataFrame([
        dict(patient="p1", tracer="FDG", fp_ml_by_organ=json.dumps({"25": 0.9, "0": 0.1})),  # 90% bone
        dict(patient="p2", tracer="FDG", fp_ml_by_organ=json.dumps({"5": 1.0})),  # liver, not bone
        dict(patient="p3", tracer="FDG", fp_ml_by_organ=json.dumps({"0": 0.5})),
        dict(patient="p4", tracer="FDG", fp_ml_by_organ=json.dumps({"91": 0.8, "0": 0.2})),  # skull = bone
        dict(patient="p5", tracer="FDG", fp_ml_by_organ=json.dumps({"0": 0.2})),
    ])
    return d, scans


def test_bone_label_ids_derived_from_json_by_name():
    """bone_label_ids on data_meta/totseg_v2_total_labels.json returns exactly the 62 bone ids
    (25 vertebrae + 24 ribs + sacrum/hips/femurs/humerus/scapula/clavicula/sternum/skull), excluding liver (5)
    and costal_cartilages (117)."""
    labels = json.loads((REPO / "data_meta" / "totseg_v2_total_labels.json").read_text())
    ids = fa.bone_label_ids(labels)
    assert len(ids) == 62
    assert {25, 91, 116} <= ids  # sacrum, skull, sternum
    assert 5 not in ids and 117 not in ids  # liver and costal cartilages are not in the user's bone list


def test_flip_rows_causes(synth):
    """flip_rows on the synthetic cohort returns 9 flips with exactly the documented causes:
    fdg_bone_fp (p1 harm), missed_fdg (p2 raw), borderline (p3 harm), registration (p4 harm,
    checked before bone-FP), psma_missed_lesion (p5 harm, TheraP only)."""
    d, scans = synth
    ids = fa.bone_label_ids(json.loads((REPO / "data_meta" / "totseg_v2_total_labels.json").read_text()))
    flips = fa.flip_rows(d, scans, ids)
    got = {(r.patient, r.rule, r.source, r.cause) for r in flips.itertuples()}
    assert got == {
        ("p1", "TheraP", "harm", "fdg_bone_fp"), ("p1", "FDG_screen", "harm", "fdg_bone_fp"),
        ("p2", "TheraP", "raw", "missed_fdg"), ("p2", "FDG_screen", "raw", "missed_fdg"),
        ("p3", "TheraP", "harm", "borderline"), ("p3", "FDG_screen", "harm", "borderline"),
        ("p4", "TheraP", "harm", "registration"), ("p4", "FDG_screen", "harm", "registration"),
        ("p5", "TheraP", "harm", "psma_missed_lesion"),
    }
    assert len(flips) == 9


def test_flip_row_values(synth):
    """A discordance flip row carries the flipped criterion name and the expert/model values (mL)."""
    d, scans = synth
    ids = fa.bone_label_ids({"25": "sacrum"})
    flips = fa.flip_rows(d, scans, ids)
    r = flips[(flips.patient == "p1") & (flips.rule == "FDG_screen") & (flips.source == "harm")].iloc[0]
    assert "FDG+/PSMA-" in r.flipped_criteria
    assert r.expert_decision == "eligible" and r.model_decision == "ineligible"
    assert r.expert_value == "0.94" and r.model_value == "1.26"


def test_classify_cause_priority_registration_before_borderline():
    """A borderline discordance flip on a patient with organ_dice 0.60 is classified 'registration'
    (registration is checked first), while the same flip at organ_dice 0.90 with >= 50% bone FP is 'fdg_bone_fp'."""
    flips = [dict(criterion="FDG+/PSMA- disease < 1.0 mL", threshold=1.0, expert_value=0.95, model_value=1.05)]
    assert fa.classify_cause(flips, organ_dice=0.60, bone_frac=0.9) == "registration"
    assert fa.classify_cause(flips, organ_dice=0.90, bone_frac=0.9) == "borderline"  # both values within 20% of 1 mL
    far = [dict(criterion="FDG+/PSMA- disease < 1.0 mL", threshold=1.0, expert_value=0.2, model_value=3.0)]
    assert fa.classify_cause(far, organ_dice=0.90, bone_frac=0.9) == "fdg_bone_fp"
    assert fa.classify_cause(far, organ_dice=0.90, bone_frac=0.1) == "fdg_other_fp"
    down = [dict(criterion="FDG+/PSMA- disease < 1.0 mL", threshold=1.0, expert_value=2.0, model_value=0.5)]
    assert fa.classify_cause(down, organ_dice=0.90, bone_frac=0.0) == "missed_fdg"
