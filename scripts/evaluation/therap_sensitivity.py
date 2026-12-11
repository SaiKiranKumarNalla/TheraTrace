"""TheraP sensitivity to the 'measurable lesion' definition (per-lesion table, 100 patients).
Eligible = max SUVmax >= 20 AND all measurable lesions SUVmax >= 10 AND FDG+/PSMA- < 1 mL (10 mm margin)."""
import pandas as pd
from sklearn.metrics import cohen_kappa_score
L = pd.read_csv("drive_sync/eval/psma_lesions.csv"); D = pd.read_csv("drive_sync/eval/discordance.csv").set_index("patient")
defs = {"all >=0.5 mL": lambda x: x.vol_ml >= 0.5, "all >=10 mm": lambda x: x.long_axis_inplane_mm >= 10,
        "<=5 targets >=10 mm (RECIST-like)": None}
def elig(src, name):
    out = {}
    for p in D.index:
        x = L[(L.patient == p) & (L.source == src)]
        if name.startswith("<=5"):
            m = x[x.long_axis_inplane_mm >= 10].nlargest(5, "long_axis_inplane_mm")
        else: m = x[defs[name](x)]
        out[p] = bool(len(m) and x.suvmax.max() >= 20 and m.suvmax.min() >= 10 and D.loc[p, f"{src}_discordant_ml_m10"] < 1)
    return pd.Series(out)
rows = []
for name in defs:
    e = elig("expert", name)
    for src in ("raw", "harm"):
        s = elig(src, name); k = cohen_kappa_score(e, s) if e.nunique() > 1 or s.nunique() > 1 else float("nan")
        rows.append(dict(definition=name, source=src, n_expert_eligible=int(e.sum()), n_model_eligible=int(s.sum()),
                         agreement=round((e == s).mean(), 2), kappa=round(k, 2)))
r = pd.DataFrame(rows); r.to_csv("docs/therap_measurable_sensitivity.csv", index=False); print(r.to_string(index=False))
