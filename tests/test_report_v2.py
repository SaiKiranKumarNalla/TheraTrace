"""Tests for petct.report_v2 (case, template, prompt) and petct.check.check_anatomy. Synthetic only; SUVbw, mL, mm."""
from __future__ import annotations

import json

from petct.check import check_anatomy
from petct.report_v2 import build_case, build_messages_v2, pretty_organ, sensitivity, template_text

ROW = {"organ_dice": 0.62, "psma_liver_suvmean": 5.6, "expert_psma_suvmax": 38.6, "expert_min_lesion_suvmax": 4.5,
       "expert_n_measurable": 3, "expert_n_lesions_below_liver": 1, "expert_discordant_ml_m5": 1.4,
       "expert_discordant_ml_m10": 0.94, "expert_discordant_ml_m15": 0.5}
P = [{"id": "P1", "organ": "sacrum", "region": "bone", "suv_max": 38.6, "vol_ml": 8.3, "long_axis_mm": 30.0, "measurable": True, "below_10": False, "below_liver": False},
     {"id": "P2", "organ": "vertebrae_T5", "region": "bone", "suv_max": 28.7, "vol_ml": 13.6, "long_axis_mm": 34.0, "measurable": True, "below_10": False, "below_liver": False},
     {"id": "P3", "organ": "hip_right", "region": "bone", "suv_max": 4.5, "vol_ml": 1.0, "long_axis_mm": 14.0, "measurable": True, "below_10": True, "below_liver": True}]
F = [{"id": "F1", "organ": "sacrum", "region": "bone", "fdg_suv_max": 6.2, "vol_ml": 2.4, "discordant_ml": 0.0, "status": "concordant"},
     {"id": "F2", "organ": "vertebrae_T5", "region": "bone", "fdg_suv_max": 4.2, "vol_ml": 2.6, "discordant_ml": 0.94, "status": "discordant"}]


def _case():
    """Expert case for a train_0001-like patient (TheraP and VISION ineligible, FDG screen eligible)."""
    return build_case("p", "expert", ROW, P, F, None)


GOOD = """ANATOMY: Bone-only PSMA disease, dominant in P1 (sacrum) and P2 (T5 vertebra). F1 (sacrum) is concordant.
F2 (T5 vertebra) is FDG+/PSMA- at the edge of P2.
CRITERIA:
TheraP: ineligible — P3 (right hip) is below the lesion uptake requirement.
VISION: ineligible — P3 (right hip) is at or below liver.
FDG_screen: eligible — the only discordant disease, F2 (T5 vertebra), is small; sensitive to the margin because it sits at the edge of P2.
DATA ISSUES: Registration quality is low."""


def test_pretty_organ_names():
    """totseg names become readable sites; soft tissue is marked as a possible node."""
    assert pretty_organ("vertebrae_T5") == "T5 vertebra" and pretty_organ("rib_right_4") == "right rib 4"
    assert pretty_organ("hip_left") == "left hip" and "lymph node" in pretty_organ("soft_tissue")


def test_case_trace_sensitivity_registration():
    """The case carries the main trace, a 5 mm margin flip for FDG_screen (1.4 mL > 1), and a low-registration flag (0.62 < 0.659)."""
    c = _case()
    assert {r["rule"]: r["decision"] for r in c["trace"]} == {"TheraP": "ineligible", "VISION": "ineligible", "FDG_screen": "eligible"}
    assert "1 mL / 5 mm -> ineligible" in c["sensitivity"]["FDG_screen"]
    assert c["registration"]["flag"] == "low" and c["psma_lesions"][1]["site"] == "T5 vertebra"


def test_template_contains_numbers_and_decisions():
    """The template states every decision with criterion values and names the discordant lesion."""
    t = template_text(_case())
    assert "TheraP: INELIGIBLE" in t and "FDG_screen: ELIGIBLE" in t and "F2 T5 vertebra" in t and "0.94 mL" in t


def test_messages_text_only_has_no_identifier():
    """The text-only prompt omits the image and the patient id, and DATA is strict JSON."""
    msg = build_messages_v2(_case(), with_image=False)
    assert all(c["type"] == "text" for c in msg[1]["content"])
    data = json.loads(msg[1]["content"][0]["text"].split("DATA:\n")[1].split("\n\n")[0])
    assert "patient" not in data and data["psma_lesions"][0]["id"] == "P1"


def test_good_anatomy_text_passes():
    """Correct sites, statuses and decisions, with no numbers (site names like 'T5' and 'rib 4' excepted), score as faithful."""
    r = check_anatomy(GOOD, _case())
    assert r["errors"] == [] and r["summary"]["faithful"] and r["summary"]["sections_present"]


def test_anatomy_errors_detected():
    """A number, an unknown ID, a wrong site, and a wrong FDG status are each reported."""
    bad = (GOOD.replace("is small", "is 0.9 mL").replace("P3 (right hip) is at", "P9 is at")
           .replace("F1 (sacrum) is concordant", "F1 (T5 vertebra) is concordant")
           .replace("F2 (T5 vertebra) is FDG+/PSMA- at the edge of P2.", "F2 (T5 vertebra) is concordant."))  # one ID per sentence: attributable
    types = sorted(e["type"] for e in check_anatomy(bad, _case())["errors"])
    assert types == ["number_in_text", "unknown_id", "wrong_site", "wrong_status"]


def test_physiological_calls_scored():
    """IDs called physiological in DATA ISSUES are scored against the model-only (no expert overlap) IDs."""
    t = GOOD.replace("Registration quality is low.", "P3 in the right hip may be physiological bladder activity.")
    r = check_anatomy(t, _case(), fp_ids={"P3"})
    assert r["physio"]["tp"] == 1 and r["physio"]["precision"] == 1.0 and r["physio"]["recall"] == 1.0


def test_list_sentence_status_and_site():
    """In a list sentence, every F ID under a 'concordant' claim is checked (F2 is discordant), and each 'site (ID)' pair is checked."""
    t = GOOD.replace("F1 (sacrum) is concordant.", "FDG lesions are concordant in the sacrum (F1) and T5 vertebra (F2).") \
            .replace("P1 (sacrum) and P2 (T5 vertebra)", "P1 (sacrum) and P2 (right hip)")
    types = sorted((e["type"], e["id"]) for e in check_anatomy(t, _case())["errors"])
    assert types == [("wrong_site", "P2"), ("wrong_status", "F2")]


def test_unlocated_explanation_and_false_alarms():
    """A generic TheraP explanation (no failing lesion cited) is reported, and flagging P1 in DATA ISSUES with no model-only region is a false alarm."""
    t = GOOD.replace("P3 (right hip) is below the lesion uptake requirement", "not all lesions are above the threshold") \
            .replace("Registration quality is low.", "The contour for P1 does not match the image.")
    r = check_anatomy(t, _case(), fp_ids=set())
    assert r["summary"]["unlocated_rules"] == ["TheraP"] and r["physio"]["false_alarms"] == ["P1"]


# ---------------------------------------------------------------- v3
from petct.report_v2 import build_case_v3, build_messages_v3, organ_group, organ_table  # noqa: E402

ORG = [{"tracer": "PSMA", "organ": "vertebrae_T5", "suv_mean": 2.0, "suv_max": 4.0, "vol_ml": 10.0},
       {"tracer": "PSMA", "organ": "vertebrae_T9", "suv_mean": 4.0, "suv_max": 6.0, "vol_ml": 30.0},
       {"tracer": "PSMA", "organ": "liver", "suv_mean": 5.6, "suv_max": 9.1, "vol_ml": 1500.0},
       {"tracer": "FDG", "organ": "liver", "suv_mean": 2.1, "suv_max": 3.0, "vol_ml": 1500.0},
       {"tracer": "PSMA", "organ": "aorta", "suv_mean": 1.5, "suv_max": 2.0, "vol_ml": 100.0},
       {"tracer": "PSMA", "organ": "gluteus_maximus_left", "suv_mean": 0.5, "suv_max": 1.0, "vol_ml": 500.0}]


def test_organ_groups_and_table():
    """Vertebrae pool into 'thoracic spine' (volume-weighted mean 3.5, max 6.0) with their lesion IDs; muscles are not reported; liver precedes the skeleton."""
    assert organ_group("vertebrae_T5") == ("Skeleton", "thoracic spine") and organ_group("gluteus_maximus_left") is None
    t = organ_table(ORG, P, F)
    names = [r["organ"] for r in t]
    spine = next(r for r in t if r["organ"] == "thoracic spine")
    assert spine["psma_suv_mean"] == 3.5 and spine["psma_suv_max"] == 6.0 and spine["psma_lesions"] == ["P2"] and spine["fdg_lesions"] == ["F2"]
    assert names.index("liver") < names.index("thoracic spine") and "blood pool (aorta)" in names
    assert next(r for r in t if r["organ"] == "liver")["fdg_suv_mean"] == 2.1


def test_messages_v3_three_images_and_blinded_source(tmp_path):
    """v3 sends MIP + two fusion images before the text, and DATA omits the patient id and the mask source."""
    png = tmp_path / "x.png"; png.write_bytes(b"\x89PNG fake")
    c = build_case_v3({**_case(), "mip_png": str(png)}, ORG, P, F, {"PSMA": str(png), "FDG": str(png)})
    msg = build_messages_v3(c)
    types = [x["type"] for x in msg[1]["content"]]
    data = json.loads(msg[1]["content"][-1]["text"].split("DATA:\n")[1].split("\n\n")[0])
    assert types == ["image", "image", "image", "text"] and "source" not in data and "organs" in data


def test_v3_numbers_checked_not_forbidden():
    """With numbers='check', table values pass (SUVmax 38.6, liver SUVmean 5.6, 0.94 mL) and an invented SUVmax 41.2 is unsupported."""
    c = build_case_v3(_case(), ORG, P, F, {})
    ok = "PSMA FINDINGS: P1 (sacrum) SUVmax 38.6; liver SUVmean 5.6.\nCONCORDANCE: F2 (T5 vertebra) is FDG+/PSMA-, 0.94 mL.\n" + GOOD.split("CRITERIA:")[1].join(["ELIGIBILITY:", ""])
    r = check_anatomy(ok, c, numbers="check")
    assert [e for e in r["errors"] if e["type"] == "unsupported_number"] == [] and r["summary"]["decision_accuracy"] == 1.0
    bad = check_anatomy(ok.replace("SUVmax 38.6", "SUVmax 41.2"), c, numbers="check")
    assert [e["sentence"] for e in bad["errors"] if e["type"] == "unsupported_number"] == ["41.2 suv"]
