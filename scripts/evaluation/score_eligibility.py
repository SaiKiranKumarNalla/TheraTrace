"""Score eligibility agreement (model vs expert) for each rule, label source and sensitivity setting.

Reads drive_sync/eval/discordance.csv; writes docs/eligibility_agreement.csv, docs/eligibility_traces.jsonl
(per patient x source, main setting: 1 mL cut-off, 10 mm margin) and prints a compact table.
"""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from petct.eligibility import evaluate
from petct.config import load_config  # paths and the main / sensitivity settings from configs/pipeline.yaml

CFG = load_config()  # published settings unless configs/pipeline.yaml is edited
EVAL, DOCS = CFG["paths"]["eval_dir"], CFG["paths"]["docs_dir"]  # drive_sync/eval, docs
MAIN_CUT, MAIN_MARGIN = float(CFG["eligibility"]["discordant_ml_cut"]), int(CFG["registration"]["margin_mm"])  # 1.0 mL, 10 mm
CUTS = [float(x) for x in CFG["eligibility"]["discordant_ml_cuts_sensitivity"]]  # 0.5, 1.0, 5.0 mL
MARGINS = [int(x) for x in CFG["registration"]["margins_sensitivity_mm"]]  # 5, 10, 15 mm
d = pd.read_csv(f"{EVAL}/discordance.csv")
from petct.eligibility import therap_targets
L = pd.read_csv(f"{EVAL}/psma_lesions.csv")  # per-lesion SUVmax + in-plane long axis -> RECIST-like TheraP targets
TG = {k: therap_targets(zip(g.suvmax, g.long_axis_inplane_mm)) for k, g in L.groupby(["patient", "source"])}

def meas(r, src):
    n_t, t_min = TG.get((r.patient, src), (0, float("nan")))  # rules 2.0 TheraP targets
    return dict(psma_suvmax=r[f"{src}_psma_suvmax"], min_lesion_suvmax=r[f"{src}_min_lesion_suvmax"], n_targets=n_t, target_min_suvmax=t_min,
                n_measurable=r[f"{src}_n_measurable"], n_lesions_below_liver=r[f"{src}_n_lesions_below_liver"],
                liver_suvmean=r["psma_liver_suvmean"], **{f"discordant_ml_m{k}": r[f"{src}_discordant_ml_m{k}"] for k in MARGINS})

def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b); po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")

rows, traces = [], []
for cut in CUTS:  # sensitivity grid: cut-off (mL) x registration margin (mm)
    for margin in MARGINS:
        dec = {src: [] for src in ("expert", "raw", "harm")}
        for _, r in d.iterrows():
            for src in dec:
                t = evaluate(meas(r, src), cut, margin); dec[src].append({x["rule"]: x["decision"] == "eligible" for x in t})
                if cut == MAIN_CUT and margin == MAIN_MARGIN: traces.append({"patient": r.patient, "source": src, "rules": t})
        for rule in ("TheraP", "VISION", "FDG_screen"):
            e = [x[rule] for x in dec["expert"]]
            for src in ("raw", "harm"):
                m = [x[rule] for x in dec[src]]
                rows.append(dict(rule=rule, source=src, cut_ml=cut, margin_mm=margin, n=len(e), expert_eligible=sum(e),
                                 model_eligible=sum(m), agreement=np.mean(np.array(e) == np.array(m)), kappa=kappa(e, m),
                                 flips_to_ineligible=sum(a and not b for a, b in zip(e, m)), flips_to_eligible=sum(b and not a for a, b in zip(e, m))))
t = pd.DataFrame(rows).round(3); t.to_csv(f"{DOCS}/eligibility_agreement.csv", index=False)
with open(f"{DOCS}/eligibility_traces.jsonl", "w") as f:
    for x in traces: f.write(json.dumps(x, default=float) + "\n")
main = t[(t.cut_ml == MAIN_CUT) & (t.margin_mm == MAIN_MARGIN)]
print(main[["rule", "source", "expert_eligible", "model_eligible", "agreement", "kappa", "flips_to_ineligible", "flips_to_eligible"]].to_string(index=False))
print("\nkappa range across 9 sensitivity settings:")
print(t.groupby(["rule", "source"]).kappa.agg(["min", "max"]).round(2).to_string())
