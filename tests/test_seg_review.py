"""Tests for petct.seg_review, petct.perturb and report_v2.template_v3. Synthetic only; SUVbw, mL, mm."""
from __future__ import annotations

from petct.check import check_anatomy
from petct.perturb import KINDS, detected, perturb
from petct.report_v2 import build_case, build_case_v3, template_v3
from petct.seg_review import DIFFUSE_BONE_MIN, check_review, review_case, tag_lesion, template_review

from test_report_v2 import F, P, ROW  # same synthetic train_0001-like patient


def _rc():
    """Review case: PSMA P3 missed (faint hip), FDG F2 missed; model has one extra region."""
    exp = {"PSMA": [dict(r) for r in P], "FDG": [dict(r) for r in F]}
    model = {"PSMA": {"n": 2, "ml": 21.0, "extra_n": 0, "extra_ml": 0.0, "extra_organs": []},
             "FDG": {"n": 2, "ml": 3.0, "extra_n": 1, "extra_ml": 0.6, "extra_organs": ["bowel"]}}
    return review_case("p", exp, {"PSMA": {"P1", "P2"}, "FDG": {"F1"}}, {"PSMA": 3.5, "FDG": 2.5}, model)


def _case3():
    """v3 case for the synthetic patient with a one-row organ table."""
    c = build_case("p", "expert", ROW, P, F, None)
    organs = [{"tracer": "PSMA", "organ": "sacrum", "suv_mean": 2.0, "suv_max": 4.0, "vol_ml": 100.0}]
    return build_case_v3(c, organs, P, F, {"PSMA": None, "FDG": None})


def test_tag_lesion_rules():
    """Faint = SUVmax < 1.5x threshold; small = < 0.5 mL; bowel counts as physiological; otherwise 'unexplained'."""
    assert tag_lesion(4.0, 0.3, "colon", "visceral", "PSMA", 3.0) == ["faint", "small", "next_to_physiological_uptake"]
    assert tag_lesion(30.0, 5.0, "rib_left_3", "bone", "PSMA", 3.0) == ["unexplained"]


def test_review_case_counts_and_tags():
    """Missed lesions, missed volume and percentage are computed from the expert rows not detected by the model."""
    t = _rc()["tracers"]
    assert t["PSMA"]["missed_n"] == 1 and t["PSMA"]["missed_lesions"][0]["id"] == "P3"
    assert t["PSMA"]["missed_lesions"][0]["tags"][0] == "faint"  # 4.5 < 1.5 x 3.5
    assert t["FDG"]["missed_ml"] == 2.6 and t["FDG"]["extra_n"] == 1 and not t["FDG"]["model_empty"]


def test_diffuse_bone_pattern():
    """Many faint missed bone lesions in one scan are tagged diffuse_bone; an empty model output is flagged."""
    rows = [{"id": f"F{i}", "organ": "femur_left", "region": "bone", "fdg_suv_max": 3.0, "vol_ml": 1.0}
            for i in range(1, DIFFUSE_BONE_MIN + 1)]
    rc = review_case("p", {"PSMA": [], "FDG": rows}, {"PSMA": set(), "FDG": set()}, {"PSMA": 3.0, "FDG": 2.5},
                     {"FDG": {"n": 0, "ml": 0.0}})
    t = rc["tracers"]["FDG"]
    assert t["model_empty"] and all("diffuse_bone" in m["tags"] for m in t["missed_lesions"])


def test_template_review_passes_check():
    """The no-LLM review text cites only DATA numbers, so check_review finds no errors."""
    rc = _rc()
    r = check_review(template_review(rc), rc)
    assert r["summary"]["n_errors"] == 0 and r["summary"]["has_section"]


def test_check_review_catches_errors():
    """An invented number, an unknown ID and a wrong site are all reported; reason agreement is scored."""
    rc = _rc()
    text = ("SEGMENTATION REVIEW: P3 (right hip) was missed because it is faint. P9 was missed. "
            "P3 (liver) is also wrong. The model missed 77.7 mL.\nMAIN FAILURE MODE: faint bone.")
    r = check_review(text, rc)
    types = {e["type"] for e in r["errors"]}
    assert {"unsupported_number", "unknown_id", "wrong_site"} <= types
    assert r["agreement"]["n_agree"] >= 1


def test_template_v3_is_faithful():
    """The deterministic v3 baseline passes check_anatomy with numbers checked (faithful by construction)."""
    c = _case3()
    r = check_anatomy(template_v3(c), c, numbers="check")
    assert r["summary"]["faithful"], r["errors"]


def test_perturb_does_not_mutate_and_records_truth():
    """Every perturbation copies the case, changes it, and returns the truth the scorer needs."""
    c = _case3()
    before = repr(c)
    for k in KINDS:
        c_img = {**c, "mip_png": "mip.png"}  # paths only, never opened
        pc, truth = perturb(c_img, k, other_mip="other.png")
        assert truth["kind"] == k and pc != c_img
    assert repr(c) == before


def test_detected_requires_words_and_target():
    """A flag counts only when DATA ISSUES has the expected words and names the perturbed lesion."""
    pc, truth = perturb(_case3(), "implausible_value")
    t = truth["target"]
    assert detected(f"IMPRESSION: x\nDATA ISSUES: {t} has an implausible SUVmax.", truth)
    assert not detected("DATA ISSUES: an implausible SUVmax somewhere.", truth)
    assert not detected(f"IMPRESSION: {t} implausible.\nDATA ISSUES: none", truth)
