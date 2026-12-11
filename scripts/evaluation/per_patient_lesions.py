"""Per-patient lesion breakdown: common (found by both), missed (expert only), extra (model only), by count and volume.

Input: drive_sync/eval/lesion_level.csv (26-connected regions; status per region from scripts/pipeline/lesion_level_eval.py).
  expert lesions: source expert_vs_<model>, status matched / missed
  model lesions:  source <model>,           status matched / extra
For each patient x tracer x model (raw = as is, harm = harmonised), all lesions and only "measurable" lesions >= 0.5 mL.
Output: docs/per_patient_lesions.csv and docs/per_patient_lesions.md (distribution over patients + worst patients).
"""
import pandas as pd

d = pd.read_csv("drive_sync/eval/lesion_level.csv")
rows = []
for min_ml in (0.0, 0.5):
    x = d[d.vol_ml >= min_ml]
    for model in ("raw", "harm"):
        ex = x[x.source == f"expert_vs_{model}"]; mo = x[x.source == model]
        for (pid, tr), g in ex.groupby(["patient", "tracer"]):
            m = mo[(mo.patient == pid) & (mo.tracer == tr)]
            ev, mv = g.vol_ml.sum(), m.vol_ml.sum()
            rows.append({"patient": pid, "tracer": tr, "model": model, "min_ml": min_ml,
                         "expert_n": len(g), "common_n": int((g.status == "matched").sum()), "missed_n": int((g.status == "missed").sum()),
                         "extra_n": int((m.status == "extra").sum()),
                         "expert_ml": round(ev, 1), "missed_ml": round(g.vol_ml[g.status == "missed"].sum(), 2),
                         "extra_ml": round(m.vol_ml[m.status == "extra"].sum(), 2),
                         "missed_pct_n": round(100 * (g.status == "missed").mean(), 1),
                         "missed_pct_ml": round(100 * g.vol_ml[g.status == "missed"].sum() / ev, 1) if ev else 0.0,
                         "extra_pct_of_model_ml": round(100 * m.vol_ml[m.status == "extra"].sum() / mv, 1) if mv else 0.0})
t = pd.DataFrame(rows); t.to_csv("docs/per_patient_lesions.csv", index=False)


def q(s):
    """median [IQR] string."""
    return f"{s.median():.1f} [{s.quantile(.25):.1f}–{s.quantile(.75):.1f}]"


summ = []
for (min_ml, model, tr), g in t.groupby(["min_ml", "model", "tracer"]):
    summ.append({"lesions": "all" if min_ml == 0 else ">= 0.5 mL", "model": model, "tracer": tr, "patients": len(g),
                 "% lesions missed": q(g.missed_pct_n), "% volume missed": q(g.missed_pct_ml),
                 "patients >10% vol missed": int((g.missed_pct_ml > 10).sum()), "patients >25% vol missed": int((g.missed_pct_ml > 25).sum()),
                 "extra lesions": q(g.extra_n), "patients with any extra": int((g.extra_n > 0).sum()),
                 "extra mL": q(g.extra_ml)})
s = pd.DataFrame(summ)
print(s.to_string(index=False))


def md(df):
    """Markdown table without the optional tabulate dependency."""
    return ("| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n" +
            "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.itertuples(index=False)))


worst = (t[(t.min_ml == 0.5) & (t.model == "harm")].sort_values("missed_pct_ml", ascending=False)
         [["patient", "tracer", "expert_n", "common_n", "missed_n", "extra_n", "expert_ml", "missed_ml", "missed_pct_ml", "extra_ml"]].head(15))
open("docs/per_patient_lesions.md", "w").write(
    "# Per-patient lesion breakdown (common / missed / extra)\n\nCommon = expert lesion touched by the model; missed = expert lesion "
    "not touched; extra = model region touching no expert lesion. 26-connectivity. Values are median [IQR] over patients.\n\n"
    + md(s) + "\n## Patients with the largest missed volume share (harmonised model, lesions >= 0.5 mL)\n\n" + md(worst))
print(worst.to_string(index=False))
