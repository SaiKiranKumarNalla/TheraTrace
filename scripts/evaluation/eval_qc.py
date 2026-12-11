"""Score the expert-free pipeline against the expert, AFTER it has run: did it flag the patients it got wrong?

Truth (expert, never seen by the pipeline), per patient, harmonised model vs expert:
  wrong_decision   a rule decided automatically (eligible / ineligible) differs from the expert's decision.
                   'indeterminate' is a referral, not a wrong decision.
  seg_failure      a tracer with > 25% of expert volume missed, or no model lesion while the expert has disease.
  needs_review     wrong_decision or seg_failure.
Pipeline (no expert): code QC status AUTO / REVIEW (petct.pipeline_qc), and, when reports exist, MedGemma's own QC lines
  'PSMA QC: accept|flag', 'FDG QC: accept|flag' (prompt v4).
Key safety number: silent errors = wrong decisions among AUTO patients (released without review).
Inputs: drive_sync/cases/pipeline.jsonl, review_cases.jsonl (truth), cases_v3.jsonl (expert decisions),
  optional reports JSONL (--reports).  Output: docs/eval_qc.md and docs/eval_qc.csv.
"""
import argparse, json, re, sys
import pandas as pd
sys.path.insert(0, "src")
from petct.config import load_config  # noqa: E402  paths and thresholds from configs/pipeline.yaml
from petct.pipeline_qc import UNEXPLAINED_FRAC, UNEXPLAINED_MIN_ML  # noqa: E402  same thresholds for QC 1.0 and 1.1

CFG = load_config()  # published settings unless configs/pipeline.yaml is edited
CASES, DOCS = CFG["paths"]["cases_dir"], CFG["paths"]["docs_dir"]  # drive_sync/cases, docs
MISSED_PCT = float(CFG["qc"]["seg_failure_missed_pct"])  # 25.0 % of expert volume missed = segmentation failure (as per_patient_lesions)
ap = argparse.ArgumentParser(); ap.add_argument("--reports", nargs="*", default=[])
ap.add_argument("--arms", default=CFG["medgemma"]["reports_arms"])  # v4.1 decision arms M1/M2/M3, all 100 patients
a = ap.parse_args()
pipe = {r["patient"]: r for r in map(json.loads, open(f"{CASES}/pipeline.jsonl"))}  # expert-free pipeline output
rev = {r["patient"]: r for r in map(json.loads, open(f"{CASES}/review_cases.jsonl"))}  # segmentation truth per tracer
exp = {c["patient"]: {r["rule"]: r["decision"] for r in c["trace"]} for c in map(json.loads, open(f"{CASES}/cases_v3.jsonl"))
       if c["source"] == "expert"}  # reference decisions (rules on expert outlines)
mg = {}
for path in a.reports:
    for r in map(json.loads, open(path)):
        if str(r.get("prompt_version", "")) == "4.0" and r.get("source") == "pipeline":  # full-cohort v4.0 run only (4.1 arms are a separate pilot, E30)
            q = {t: m.group(1).lower() for t in ("PSMA", "FDG")
                 if (m := re.search(rf"{t}\s+QC\s*:\s*\**\s*(accept|flag)", r["report"], re.I))}
            mg[r["patient"]] = q
arms: dict[str, dict[str, bool]] = {}  # arm -> patient -> MedGemma asked for review (either tracer flagged)
try:
    for r in map(json.loads, open(a.arms)):
        if str(r.get("prompt_version", "")) == "4.1":  # only the decision-arm prompt; superseded rows live in another file
            q = re.findall(r"(PSMA|FDG)\s+QC\s*:\s*\**\s*(accept|flag)", r["report"], re.I)  # both QC lines
            arms.setdefault(r["arm"], {})[r["patient"]] = any(v.lower() == "flag" for _, v in q)  # flag on any tracer -> review
except FileNotFoundError:  # arms not run yet: their rows show 'not run yet'
    pass


VARIANTS = [  # (name, description); V0-V3 add one fixed check each; V4 hands every non-hard decision to MedGemma
    ("V0", "no QC, rules 2.0 (empty FDG passes the FDG criterion)"),
    ("V1", "rules 2.1: indeterminate decisions -> review"),
    ("V2", "V1 + no-lesions flag"),
    ("V3a", "V2 + unexplained-uptake flag, QC 1.0 (all organs outside the normal list)"),
    ("V3", "V2 + unexplained-uptake flag, QC 1.1 (bone, prostate, soft tissue only)"),
    ("V4", "V2 + MedGemma decides (reads the unexplained-uptake data and images; its accept/flag replaces the fixed flag)"),
    ("M1", "MedGemma alone, images only (prompt 4.1)"),
    ("M2", "MedGemma alone, images + pipeline numbers (prompt 4.1)"),
    ("M3", "MedGemma alone, images + numbers + QC 1.1 result (prompt 4.1)"),
    ("V3+M3", "QC rule V3 OR MedGemma M3 (either asks for review)"),
]

rows = []
for pid, p in pipe.items():
    c, q = p["case"], p["qc"]
    m21 = {r["rule"]: r["decision"] for r in c["trace"]}
    m20 = {k: ("eligible" if d == "indeterminate" else d) for k, d in m21.items()}  # 2.0: unassessable FDG criterion passed
    seg = [t for t, x in rev[pid]["tracers"].items()
           if x["expert_n"] > 0 and ((x["missed_pct_ml"] or 0) > MISSED_PCT or x["model_n"] == 0)]
    flags = {f["flag"] for t in q["tracers"].values() for f in t["flags"] if f["level"] == "flag"}
    ind = any(d == "indeterminate" for d in m21.values())
    mgq = mg.get(pid, {})
    mg_flag = None if not mgq else any(v == "flag" for v in mgq.values())
    rev_ = {"V0": False, "V1": ind, "V2": ind or "no_lesions" in flags}
    rev_["V3"] = rev_["V2"] or "unexplained_uptake" in flags
    # QC 1.0 flag recomputed from the stored 1.0 volume with the same thresholds (before/after comparison)
    rev_["V3a"] = rev_["V2"] or any((t["unexplained_ml_v10"] or 0) >= UNEXPLAINED_MIN_ML and (t["unexplained_ml_v10"] or 0) >= UNEXPLAINED_FRAC * t["model_ml"]
                                    for t in q["tracers"].values())
    # V4: hard checks (indeterminate, no lesions) still force review; every other call is MedGemma's accept/flag
    rev_["V4"] = None if mg_flag is None else rev_["V2"] or mg_flag
    for m in ("M1", "M2", "M3"):  # pure MedGemma decision, no fixed checks, so the arms measure the model alone
        rev_[m] = arms.get(m, {}).get(pid)
    rev_["V3+M3"] = None if rev_["M3"] is None else rev_["V3"] or rev_["M3"]  # best-of-both combination
    wrong = {v: [k for k, d in (m20 if v == "V0" else m21).items() if d != "indeterminate" and d != exp[pid][k]] for v, _ in VARIANTS}
    row = {"patient": pid, "seg_failures": ", ".join(seg), "wrong_decisions": ", ".join(wrong["V1"]),
           "wrong_decisions_rules20": ", ".join(wrong["V0"]), "qc_status": q["status"], "qc_reasons": "; ".join(q["reasons"]),
           "medgemma_psma": mgq.get("PSMA"), "medgemma_fdg": mgq.get("FDG")}
    for v, _ in VARIANTS:
        row[f"{v}_review"] = rev_[v]
        row[f"{v}_needs_review"] = bool(wrong[v] or seg)
    rows.append(row)
d = pd.DataFrame(rows).sort_values("patient")
d.to_csv(f"{DOCS}/eval_qc.csv", index=False)  # per-patient table


def md(df: pd.DataFrame) -> str:
    """Markdown table without the optional tabulate dependency."""
    return ("| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n" +
            "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.itertuples(index=False)))


res = []
for v, desc in VARIANTS:
    s = d[f"{v}_review"].notna()
    if not s.any():
        res.append({"variant": v, "pipeline": desc, "patients": 0, "sent to review": "not run yet", "needs review (truth)": "",
                    "caught": "", "false alarms": "", "**silent errors** (wrong decision released)": "", "sensitivity": "",
                    "specificity": ""}); continue
    x = d[s]
    flag, need = x[f"{v}_review"].astype(bool), x[f"{v}_needs_review"]
    wrong = x["wrong_decisions_rules20" if v == "V0" else "wrong_decisions"] != ""
    tp, fp, fn, tn = int((flag & need).sum()), int((flag & ~need).sum()), int((~flag & need).sum()), int((~flag & ~need).sum())
    res.append({"variant": v, "pipeline": desc, "patients": len(x), "sent to review": int(flag.sum()),
                "needs review (truth)": int(need.sum()), "caught": tp, "false alarms": fp,
                "**silent errors** (wrong decision released)": int((~flag & wrong).sum()),
                "sensitivity": f"{tp / (tp + fn):.2f}" if tp + fn else "n/a", "specificity": f"{tn / (tn + fp):.2f}" if tn + fp else "n/a"})
n_un = sum(p["qc"]["tracers"]["PSMA"]["unexplained_ml"] is not None for p in pipe.values())
txt = ("# Does the expert-free pipeline know when to ask for review? (variant ladder)\n\n"
       f"{len(d)} patients, harmonised model. Expert outlines used only here, after the pipeline ran. Truth per patient: "
       f"needs review = a wrong automatic decision (eligible/ineligible differing from the expert; 'indeterminate' is a "
       f"referral, not an error) or a tracer with > {MISSED_PCT:g}% of expert volume missed / no model lesion. "
       f"Unexplained-uptake data available for {n_un}/{len(d)} patients (V3+ equal V2 for the rest). "
       "QC thresholds fixed a priori. V4 lets MedGemma make every review decision except the hard checks.\n\n"
       + md(pd.DataFrame(res)))
open(f"{DOCS}/eval_qc.md", "w").write(txt)  # variant ladder summary
print(txt)
