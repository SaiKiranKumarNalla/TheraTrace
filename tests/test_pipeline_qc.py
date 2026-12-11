"""Tests for petct.pipeline_qc (expert-free QC). Synthetic only; mL, SUVbw."""
from petct.pipeline_qc import pipeline_qc, tracer_qc

ROWS = [{"id": "P1", "organ": "vertebrae_L1", "vol_ml": 20.0}, {"id": "P2", "organ": "rib_left_3", "vol_ml": 5.0}]
CASE = {"trace": [{"rule": "TheraP", "decision": "eligible"}], "registration": {"flag": "ok"}}


def test_empty_segmentation_is_flagged():
    """No lesion segmented for a tracer -> 'flag' (absence of disease cannot be confirmed)."""
    q = tracer_qc("FDG", [], None)
    assert q["status"] == "flag" and q["flags"][0]["flag"] == "no_lesions"


def test_unexplained_uptake_thresholds():
    """Unexplained uptake flags only when >= 5 mL and >= 25% of the segmented volume (25 mL here)."""
    s = lambda ml: {"unexplained_ml": ml, "unexplained_n": 3, "cutoff_suv": 3.0}
    assert tracer_qc("PSMA", ROWS, s(7.0))["status"] == "flag"  # 7 >= 5 and >= 6.25
    assert tracer_qc("PSMA", ROWS, s(6.0))["status"] == "ok"  # below 25% of 25 mL
    assert tracer_qc("PSMA", ROWS, s(4.0))["status"] == "ok" and tracer_qc("PSMA", ROWS, None)["unexplained_ml"] is None


def test_physiological_site_is_check_not_flag():
    """A model lesion in the bladder is a 'check' note, not a review flag."""
    q = tracer_qc("PSMA", ROWS + [{"id": "P3", "organ": "urinary_bladder", "vol_ml": 2.0}], None)
    assert q["status"] == "check" and "P3" in q["flags"][0]["detail"]


def test_pipeline_status():
    """REVIEW when a tracer is flagged or a rule is indeterminate; otherwise AUTO."""
    assert pipeline_qc(ROWS, ROWS, {}, CASE)["status"] == "AUTO"
    assert pipeline_qc(ROWS, [], {}, CASE)["status"] == "REVIEW"
    ind = {**CASE, "trace": [{"rule": "FDG_screen", "decision": "indeterminate"}]}
    assert "FDG_screen: indeterminate" in pipeline_qc(ROWS, ROWS, {}, ind)["reasons"]


def test_disease_site_excludes_physiological_organs():
    """QC 1.1 counts unexplained uptake only in bone (not skull), prostate and soft tissue / unlabelled regions."""
    from petct.pipeline_qc import disease_site
    assert disease_site("vertebrae_L3") and disease_site("rib_left_4") and disease_site("prostate")  # metastatic sites
    assert disease_site("soft_tissue") and disease_site(None) and disease_site(float("nan"))  # nodes / no label
    assert not disease_site("skull") and not disease_site("liver") and not disease_site("aorta")  # glands, liver, blood pool
    assert not disease_site("kidney_left") and not disease_site("small_bowel")  # excretion / bowel spill-over


def test_unexplained_summary_keeps_both_definitions():
    """unexplained_summary returns the QC 1.1 disease-site volume and the QC 1.0 total (head/neck excluded from both)."""
    from petct.pipeline_qc import unexplained_summary
    comps = [{"organ": "vertebrae_T4", "vol_ml": 2.0, "head_neck": False},
             {"organ": "liver", "vol_ml": 50.0, "head_neck": False},
             {"organ": "soft_tissue", "vol_ml": 1.0, "head_neck": True}]  # head/neck: excluded everywhere
    s = unexplained_summary(comps)
    assert s["unexplained_ml"] == 2.0 and s["unexplained_n"] == 1
    assert s["unexplained_ml_v10"] == 52.0 and s["unexplained_n_v10"] == 2


def test_qc_arms_inputs(tmp_path):
    """v4.1 arms: M1 sends images without DATA, M2 adds DATA without QC, M3 adds the QC 1.1 block; QC 1.0 never sent."""
    import base64
    from petct.report_v2 import build_messages_qc
    png = tmp_path / "x.png"
    png.write_bytes(base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="))
    case = {"mip_png": str(png), "fused_png": {}, "psma_lesions": [], "fdg_lesions": [], "trace": []}
    qc = {"tracers": {"PSMA": {"flags": [], "unexplained_ml": 3.0, "unexplained_ml_v10": 200.0}}}
    t = {a: build_messages_qc(case, qc, a)[1]["content"][-1]["text"] for a in ("M1", "M2", "M3")}
    assert "DATA" not in t["M1"] and "DATA" in t["M2"] and "quality_control" not in t["M2"]
    assert "quality_control" in t["M3"] and "200.0" not in t["M3"]  # only the QC 1.1 volume reaches MedGemma
