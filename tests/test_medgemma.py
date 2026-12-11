"""Tests for the backend-independent MedGemma helpers and the prediction-source switch (no GPU, no model)."""
from petct import medgemma, stream


def test_input_kind_recognises_every_input_file():
    """Each input JSONL type is identified from the keys of its first row."""
    assert medgemma.input_kind({"qc_arm": "M1", "qc": {}}) == "qcarm"  # qc_arm wins over qc
    assert medgemma.input_kind({"qc": {}}) == "pipeline"
    assert medgemma.input_kind({"tracers": []}) == "review"
    assert medgemma.input_kind({"truth": {}}) == "perturb"
    assert medgemma.input_kind({"organs": {}}) == "v3"
    assert medgemma.input_kind({"psma_lesions": []}) == "v2"
    assert medgemma.input_kind({"table": {}}) == "table"


def test_output_paths_match_the_published_file_names():
    """Modal and local backends write to the same files, and smoke runs never mix with full runs."""
    assert medgemma.output_path("qcarm", "26b") == "drive_sync/cases/reports_qcarms_26b.jsonl"
    assert medgemma.output_path("qcarm", "26b", smoke=True) == "drive_sync/cases/reports_qcarms_26b_smoke.jsonl"
    assert medgemma.output_path("v3", "4b", prompt="v31") == "drive_sync/cases/reports_v31_4b.jsonl"
    assert medgemma.output_path("v2", "4b", arm="text") == "drive_sync/cases/reports_v2_4b_text.jsonl"
    assert medgemma.output_path("table", "4b") == "docs/reports_4b.jsonl"


def test_prediction_source_switches_to_a_local_folder(monkeypatch):
    """Without PETCT_PRED_DIR predictions come from the Drive remote via rclone; with it, from a local folder via cp."""
    monkeypatch.delenv("PETCT_PRED_DIR", raising=False)
    assert stream.pred_copy_cmd() == ["rclone", "copyto"]
    assert stream.pred_root().startswith("gdrive:")
    monkeypatch.setenv("PETCT_PRED_DIR", "/data/preds/")
    assert stream.pred_copy_cmd() == ["cp"]
    assert stream.pred_root() == "/data/preds"  # trailing slash removed
