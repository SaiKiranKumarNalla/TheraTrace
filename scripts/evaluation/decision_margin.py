"""Decision margin: are segmentation errors only consequential for patients near a criterion threshold?

For each patient and rule, the margin is measured on the EXPERT labels (the reference), then agreement between expert and
model decisions is stratified by it. Margins (1 mL cut-off, 10 mm margin, as in the main analysis):
  FDG screen : |FDG+/PSMA- volume - 1 mL|                                   near: < 1 mL
  VISION     : ineligible -> lesions at/below liver (removing them flips)      near: <= 3 lesions
               eligible   -> (lowest measurable SUVmax - liver SUVmean)/liver  near: < 0.5 (a faint lesion added would flip)
  TheraP     : (rules 2.0, RECIST-like targets) the cheapest single change that flips it: target lesions with SUVmax < 10 (count),
               |SUVmax - 20| / 20, |FDG+/PSMA- volume - 1 mL|                  near: exactly 1 faint target, no target,
               eligible with faintest target < 12.5, SUVmax within 25% of 20, or within 1 mL of the cut-off
               "saturated" = >= 4 target lesions below SUVmax 10 (no plausible miss/add changes it)
The near/far cut-offs are chosen after seeing the data (exploratory), and stated as such.
Inputs: drive_sync/eval/discordance.csv, drive_sync/eval/psma_lesions.csv. Output: docs/decision_margin.{csv,md}.
"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from petct.eligibility import evaluate
from petct.report_v2 import measurements

d = pd.read_csv("drive_sync/eval/discordance.csv")
les = pd.read_csv("drive_sync/eval/psma_lesions.csv")
assert len(d) == 100, "expected 100 patients (ERRORS.md E19)"
below10 = (les[(les.source == "expert") & (les.vol_ml >= 0.5) & (les.suvmax < 10)].groupby("patient").size())  # measurable, SUVmax < 10


def kappa(a, b):
    """Unweighted Cohen kappa for boolean vectors (same formula as score_eligibility.py)."""
    a, b = np.asarray(a, float), np.asarray(b, float); po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


rows = []
for _, r in d.iterrows():
    lz = {s: list(zip(les[(les.patient == r.patient) & (les.source == s)].suvmax,
                      les[(les.patient == r.patient) & (les.source == s)].long_axis_inplane_mm)) for s in ("expert", "raw", "harm")}
    dec = {s: {x["rule"]: x["decision"] == "eligible" for x in evaluate(measurements(r, s, lz[s]))} for s in ("expert", "raw", "harm")}
    tg = sorted([l for l in lz["expert"] if l[1] >= 10], key=lambda l: -l[1])[:5]  # RECIST-like targets (rules 2.0)
    n10 = sum(l[0] < 10 for l in tg)  # targets below SUVmax 10: removing/missing them could flip TheraP
    disc, liver = r.expert_discordant_ml_m10, r.psma_liver_suvmean
    vis_near = (r.expert_n_lesions_below_liver <= 3 if not dec["expert"]["VISION"]
                else (r.expert_min_lesion_suvmax - liver) / liver < 0.5)
    tmin = min((l[0] for l in tg), default=float("nan"))
    ther_near = (n10 == 1 or not tg  # one faint target, or no target at all: a single lesion change flips it
                 or (n10 == 0 and tmin < 12.5)  # eligible but the faintest target is within 25% of SUVmax 10
                 or abs(r.expert_psma_suvmax - 20) / 20 < 0.25 or abs(disc - 1) < 1)
    for rule, near, extra in (("FDG_screen", abs(disc - 1) < 1, ""), ("VISION", vis_near, ""),
                              ("TheraP", ther_near, "saturated" if n10 >= 4 else "")):
        rows.append({"patient": r.patient, "rule": rule, "stratum": "near" if near else "far", "note": extra,
                     "expert": dec["expert"][rule], "raw": dec["raw"][rule], "harm": dec["harm"][rule],
                     "n_below10": n10, "fdg_psma_neg_ml": round(disc, 2), "n_below_liver": int(r.expert_n_lesions_below_liver)})
t = pd.DataFrame(rows); t.to_csv("docs/decision_margin.csv", index=False)

summ = []
for (rule, st), g in t.groupby(["rule", "stratum"]):
    for src in ("raw", "harm"):
        summ.append({"rule": rule, "stratum": st, "model": src, "patients": len(g), "flips": int((g.expert != g[src]).sum()),
                     "agreement": round((g.expert == g[src]).mean(), 2), "kappa": round(kappa(g.expert, g[src]), 2)})
s = pd.DataFrame(summ)
sat = t[(t.rule == "TheraP") & (t.note == "saturated")]
txt = (f"TheraP (RECIST-like) saturated (>= 4 target lesions below SUVmax 10 on expert labels): {len(sat)}/100 patients, "
       f"all expert-ineligible: {bool((~sat.expert).all())}; flips among them (harmonised): {int((sat.expert != sat.harm).sum())}.")
print(s.to_string(index=False)); print(txt)


def md(df):
    """Markdown table without the optional tabulate dependency."""
    return ("| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n" +
            "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.itertuples(index=False)))


open("docs/decision_margin.md", "w").write(
    "# Decision margin: segmentation errors matter near thresholds\n\n"
    "Margin measured on the expert labels (definitions in `scripts/evaluation/decision_margin.py`; near/far cut-offs chosen after "
    "seeing the data, so this analysis is exploratory). Flips = model decision differs from the expert-label decision. This file only defines the near/far strata; its flip counts use rules v2.0 targets. The paper reports near/far agreement on rules v2.1 from docs/paper_metrics.md.\n\n"
    + md(s) + "\n" + txt + "\n")
