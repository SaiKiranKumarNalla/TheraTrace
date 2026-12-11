"""Pick the 20 pilot patients for the MedGemma decision arms and write one input row per patient x arm.

Same 20 patients in every arm, stratified on the evaluation truth so the pilot can show both kinds of error:
10 that need review and 10 that do not (eval_qc.csv, seed 42). The truth is used only to choose the sample;
nothing from the expert reaches the prompts (rows carry the expert-free pipeline case and QC 1.1).
Output: drive_sync/cases/qc_arms.jsonl rows {patient, source: M1|M2|M3, qc_arm, case, qc}.
Usage: .venv/bin/python scripts/pipeline/build_qc_arms.py [n_per_group=10] [seed=42]
       n_per_group=0 -> all patients (full 100-patient run, user decision 2026-12-09)
"""
import json, sys
import pandas as pd
sys.path.insert(0, "src")
from petct.config import load_config  # noqa: E402  seed and paths from configs/pipeline.yaml

CFG = load_config()  # published settings unless configs/pipeline.yaml is edited
CASES = CFG["paths"]["cases_dir"]  # drive_sync/cases
N, SEED = (int(sys.argv[1]) if len(sys.argv) > 1 else 10), (int(sys.argv[2]) if len(sys.argv) > 2 else int(CFG["seed"]))  # seed 42
ev = pd.read_csv(f"{CFG['paths']['docs_dir']}/eval_qc.csv")  # evaluation truth, used only to stratify the pilot sample
need = ev[ev["V1_needs_review"]].patient.sample(N, random_state=SEED) if N else ev[ev["V1_needs_review"]].patient  # problem patients
fine = ev[~ev["V1_needs_review"]].patient.sample(N, random_state=SEED) if N else ev[~ev["V1_needs_review"]].patient  # patients the pipeline handled correctly
pick = set(need) | set(fine) if N else set(ev.patient)  # N=0: every patient, no sampling
pipe = {r["patient"]: r for r in map(json.loads, open(f"{CASES}/pipeline.jsonl")) if r["patient"] in pick}
assert all(p["qc"]["qc_version"] == "1.1" for p in pipe.values()), "rebuild pipeline.jsonl with QC 1.1 first"
with open(f"{CASES}/qc_arms.jsonl", "w") as f:  # MedGemma input rows, one per patient x arm
    for pid in sorted(pick):
        for arm in ("M1", "M2", "M3"):  # source = arm keeps the resume key unique per patient x arm
            f.write(json.dumps({"patient": pid, "source": arm, "qc_arm": arm, "case": pipe[pid]["case"], "qc": pipe[pid]["qc"]}) + "\n")
print(f"{len(pick)} patients x 3 arms -> {CASES}/qc_arms.jsonl; need review: {len(need)}")
