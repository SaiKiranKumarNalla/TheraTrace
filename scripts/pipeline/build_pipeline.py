"""Run the expert-free chain for every patient: model (harmonised) outlines -> QC flags -> rules (rules 2.1, already in
cases_v3) -> MedGemma input. Nothing here reads the expert outlines.

Inputs: drive_sync/cases/cases_v3.jsonl (source harm), drive_sync/eval/anatomy_{psma,fdg}.csv (source harm: id, organ,
  vol_ml), drive_sync/eval/unexplained_scans.csv (cut-off per scan) and drive_sync/eval/unexplained.csv (components;
  summed per scan by pipeline_qc.unexplained_summary: QC 1.1 disease sites, plus the QC 1.0 total for comparison).
Output: drive_sync/cases/pipeline.jsonl rows {patient, source: "pipeline", qc, case}; prints the AUTO/REVIEW split.
"""
import json, os, sys
import pandas as pd
sys.path.insert(0, "src")
from petct.config import load_config  # noqa: E402  paths from configs/pipeline.yaml
from petct.pipeline_qc import pipeline_qc, unexplained_summary  # noqa: E402

CFG = load_config()  # published settings unless configs/pipeline.yaml is edited
EVAL, CASES = CFG["paths"]["eval_dir"], CFG["paths"]["cases_dir"]  # drive_sync/eval, drive_sync/cases
SRC = "harm"  # the pipeline arm: model output harmonised to the scan's own SUV cut-off (no expert input)
ap, af = pd.read_csv(f"{EVAL}/anatomy_psma.csv"), pd.read_csv(f"{EVAL}/anatomy_fdg.csv")
ap, af = ap[ap.source == SRC], af[af.source == SRC]
cols = ["id", "organ", "vol_ml"]  # in_expert is deliberately not read: it is evaluation information
us = pd.read_csv(f"{EVAL}/unexplained_scans.csv") if os.path.exists(f"{EVAL}/unexplained_scans.csv") else None  # per-scan cut-off
uc = pd.read_csv(f"{EVAL}/unexplained.csv", usecols=["patient", "tracer", "id", "organ", "vol_ml", "head_neck"])  # no eval column
uc = uc.drop_duplicates(["patient", "tracer", "id"])  # retried patients were appended twice (E30)
us = us.drop_duplicates(["patient", "tracer"]) if us is not None else None
rows, n_un = [], 0
for c in map(json.loads, open(f"{CASES}/cases_v3.jsonl")):  # one case per patient x label source
    if c["source"] != SRC:
        continue
    pid = c["patient"]
    scans = {}
    if us is not None:
        for _, s in us[us.patient == pid].iterrows():
            comp = uc[(uc.patient == pid) & (uc.tracer == s.tracer)].to_dict("records")
            scans[s.tracer] = {"cutoff_suv": s.cutoff_suv, **unexplained_summary(comp)}
    n_un += bool(scans)
    qc = pipeline_qc(ap[ap.patient == pid][cols].to_dict("records"), af[af.patient == pid][cols].to_dict("records"), scans, c)
    rows.append({"patient": pid, "source": "pipeline", "qc": qc, "case": c})
with open(f"{CASES}/pipeline.jsonl", "w") as f:  # expert-free pipeline output
    f.writelines(json.dumps(r, allow_nan=False) + "\n" for r in rows)
st = pd.Series([r["qc"]["status"] for r in rows]).value_counts().to_dict()
print(f"pipeline: {len(rows)} patients, {st}; unexplained-uptake available for {n_un}")
