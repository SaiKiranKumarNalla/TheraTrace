"""Q2: run TheraTrace-Check over every AI-physician report of one run and count errors by type.

Each report is checked against the data it was given (model case + the QC numbers shown to it, qc_as_shown), so a
number is only an error when it is absent from that input. Absence claims are not checked (lower bound on errors).
Usage: .venv/bin/python scripts/evaluation/check_reports.py REPORTS.jsonl [--arm M3]
Output: printed summary and docs/q2_<tag>.csv (one row per report: patient, arm, n_errors, error types).
"""
import argparse, json, sys
from collections import Counter
import pandas as pd
sys.path.insert(0, "src")
from petct.check import check_anatomy  # noqa: E402  numbers, sites, FDG status, decisions
from petct.pipeline_qc import qc_as_shown  # noqa: E402  the QC values each prompt version actually saw
from petct.config import load_config  # noqa: E402  paths from configs/pipeline.yaml

ap = argparse.ArgumentParser(); ap.add_argument("reports"); ap.add_argument("--arm", default=None)  # arm filter for 4.1 runs
ap.add_argument("--tag", default="check"); a = ap.parse_args()
CFG = load_config()  # published settings unless configs/pipeline.yaml is edited
pipe = {r["patient"]: r for r in map(json.loads, open(f"{CFG['paths']['cases_dir']}/pipeline.jsonl"))}  # model case + QC per patient
rows, types = [], Counter()
for r in map(json.loads, open(a.reports)):
    if a.arm and r.get("arm") != a.arm:  # keep one decision arm
        continue
    p = pipe[r["patient"]]
    case = {**p["case"], "quality_control": qc_as_shown(p["qc"], str(r["prompt_version"]))}  # the input it was given
    res = check_anatomy(r["report"], case, set(), numbers="check")  # 4.x prompts allow numbers taken from DATA
    t = Counter(e["type"] for e in res["errors"]); types.update(t)  # per-report and cohort error counts
    rows.append({"patient": r["patient"], "arm": r.get("arm"), "n_errors": len(res["errors"]), **t})
d = pd.DataFrame(rows).fillna(0)
d.to_csv(f"{CFG['paths']['docs_dir']}/q2_{a.tag}.csv", index=False)  # per-report table for the paper
print(f"{len(d)} reports, error-free {int((d.n_errors == 0).sum())}, errors {int(d.n_errors.sum())}: {dict(types)}")
