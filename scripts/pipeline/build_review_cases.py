"""Build segmentation-review cases (one per patient, both tracers) for the harmonised model vs the expert.

Inputs:
  drive_sync/eval/anatomy_{psma,fdg}.csv  expert rows (IDs as on the expert MIP) and model rows (in_expert flag,
                                          centroid in mm); FDG rows are in PSMA space (registered)
  drive_sync/eval/lesion_level.csv        expert_vs_harm status matched/missed per expert region (native space)
  drive_sync/eval/discordance.csv         expert outline thresholds psma_thr / fdg_thr (SUVbw)
Detection status of each expert lesion:
  PSMA: exact, joined from lesion_level on (SUVmax, volume) within rounding tolerance (same mask, same grid).
  FDG and the few unjoined PSMA lesions: approximate. lesion_level FDG is on the native FDG grid, the anatomy rows on
  the PSMA grid, so they cannot be joined. An expert lesion counts as detected when a model region that overlaps the
  expert mask (in_expert) lies within the sum of the two equivalent-sphere radii (centroid distance). Validated on
  PSMA against the exact status: 97.8% agreement (6762 lesions; 72 false detections, 75 false misses).
Usage: python scripts/pipeline/build_review_cases.py [harm|raw]
Outputs (suffix _raw for raw): drive_sync/cases/review_cases.jsonl, drive_sync/cases/review_template.jsonl (no-LLM baseline),
  docs/review_tags.md (cohort summary of missed volume by tag and organ).
"""
import json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, "src")
from petct.report_v2 import organ_group  # noqa: E402
from petct.seg_review import TAGS, review_case, template_review  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else "harm"  # harm = main arm (MedGemma review input); raw = model as is, for the document
SUFFIX = "" if MODEL == "harm" else f"_{MODEL}"  # harm keeps the original file names
ap, af = pd.read_csv("drive_sync/eval/anatomy_psma.csv"), pd.read_csv("drive_sync/eval/anatomy_fdg.csv")
ll = pd.read_csv("drive_sync/eval/lesion_level.csv")
disc = pd.read_csv("drive_sync/eval/discordance.csv").set_index("patient")
ll = ll[ll.source == f"expert_vs_{MODEL}"].copy()
groups = {k: g[["suvmax", "vol_ml", "status"]].values for k, g in ll.groupby(["patient", "tracer"])}


def lookup(pid, tr, suv, vol):
    """Status of the lesion_level expert region matching (SUVmax, volume) within rounding tolerance, else None.

    Tolerance: SUVmax within 0.01 and volume within 1% (+0.001 mL); lesion_level stores 3 / 4 decimals.
    """
    g = groups.get((pid, tr))
    if g is None:
        return None
    err = abs(g[:, 0].astype(float) - suv) / 0.01 + abs(g[:, 1].astype(float) - vol) / (0.01 * vol + 1e-3)
    i = err.argmin()
    return g[i, 2] if err[i] <= 2 else None


def near(e: pd.DataFrame, m: pd.DataFrame) -> np.ndarray:
    """Per expert lesion: True if any model region lies within the sum of equivalent-sphere radii (mm) of it."""
    if not len(m) or not len(e):
        return np.zeros(len(e), bool)
    re_ = (3 * e.vol_ml.values * 1000 / (4 * np.pi)) ** (1 / 3)  # mL -> mm^3 -> radius mm
    rm = (3 * m.vol_ml.values * 1000 / (4 * np.pi)) ** (1 / 3)
    c = ["cx_mm", "cy_mm", "cz_mm"]
    d = np.sqrt(((e[c].values[:, None, :] - m[c].values[None]) ** 2).sum(-1))  # centroid distances (mm)
    return (d <= re_[:, None] + rm[None]).any(1)


V3 = {(c["patient"], c["source"]): c for c in map(json.loads, open("drive_sync/cases/cases_v3.jsonl"))}
DEC = {k: {r["rule"]: r["decision"] for r in c["trace"]} for k, c in V3.items()}  # rules 2.1 decisions per source
n_exact = n_psma = 0
cases, out_t = [], []
for pid in sorted(set(ap.patient)):
    expert, detected, model = {}, {}, {}
    for tr, a, col in (("PSMA", ap, "suv_max"), ("FDG", af, "fdg_suv_max")):
        e = a[(a.patient == pid) & (a.source == "expert")]
        m = a[(a.patient == pid) & (a.source == MODEL)]
        hit = near(e, m[m.in_expert.astype(bool)])  # approximate status (FDG, PSMA fallback)
        det = set()
        for r, h in zip(e.to_dict("records"), hit):
            s = lookup(pid, tr, r[col], r["vol_ml"]) if tr == "PSMA" else None
            if tr == "PSMA":
                n_psma += 1; n_exact += s is not None
            if s == "matched" or (s is None and h):
                det.add(r["id"])
        expert[tr], detected[tr] = e.to_dict("records"), det
        x = m[~m.in_expert.astype(bool)]
        model[tr] = {"n": len(m), "ml": float(m.vol_ml.sum()), "extra_n": len(x), "extra_ml": float(x.vol_ml.sum()),
                     "extra_organs": sorted({(organ_group(o) or ("", "other"))[1] for o in x.organ}),
                     "extra": x.sort_values("vol_ml", ascending=False).head(15)  # IDs as labelled on the model MIP
                              .rename(columns={col: "suv_max"})[["id", "organ", "suv_max", "vol_ml"]].to_dict("records")}
    thr = {"PSMA": float(disc.loc[pid, "psma_thr"]), "FDG": float(disc.loc[pid, "fdg_thr"])}
    rc = review_case(pid, expert, detected, thr, model)
    rc["decisions"] = {r["rule"]: {"expert": DEC[(pid, "expert")][r["rule"]], "model": DEC[(pid, MODEL)][r["rule"]]}
                       for r in V3[(pid, "expert")]["trace"]}  # does the segmentation difference change a decision?
    cases.append(rc)
    out_t.append({"patient": pid, "text": template_review(rc)})

assert n_exact >= 0.98 * n_psma, f"only {n_exact}/{n_psma} PSMA expert lesions joined to lesion_level"
n_join, n_all = n_exact, n_psma  # reported in the summary
os.makedirs("drive_sync/cases", exist_ok=True)
with open(f"drive_sync/cases/review_cases{SUFFIX}.jsonl", "w") as f:
    f.writelines(json.dumps(c, allow_nan=False) + "\n" for c in cases)
with open(f"drive_sync/cases/review_template{SUFFIX}.jsonl", "w") as f:
    f.writelines(json.dumps(t) + "\n" for t in out_t)

# cohort summary: share of missed volume per tag and per organ group
rows = []
for c in cases:
    for tr, t in c["tracers"].items():
        rows.append({"tracer": tr, "missed_ml": t["missed_ml"] or 0.0, "model_empty": t["model_empty"] and t["expert_n"] > 0,
                     **{f"tag_{k}": v or 0.0 for k, v in t["missed_ml_by_tag"].items()}})
d = pd.DataFrame(rows)
lines = [f"# Segmentation review: why missed expert volume was missed ({MODEL} model, rule tags)", "",
         f"PSMA status exact for {n_join}/{n_all} expert lesions; FDG status by centroid distance (97.8% agreement on PSMA). Tags overlap (a lesion can be faint and small), "
         "so shares can sum to more than 100%.", "",
         "| tracer | missed mL | scans with empty model output | " + " | ".join(f"% {t}" for t in TAGS) + " |",
         "|---|---|---|" + "---|" * len(TAGS)]
for tr, g in d.groupby("tracer"):
    tot = g.missed_ml.sum()
    lines.append(f"| {tr} | {tot:.0f} | {int(g.model_empty.sum())} | " +
                 " | ".join(f"{100 * g[f'tag_{t}'].sum() / tot:.0f}" for t in TAGS) + " |")
org = {}
for c in cases:
    for tr, t in c["tracers"].items():
        for o in t["missed_by_organ"]:
            org[(tr, o["organ_group"])] = org.get((tr, o["organ_group"]), 0.0) + o["vol_ml"]
lines += ["", "## Missed volume by organ group (top 8 per tracer)", "", "| tracer | organ group | missed mL |", "|---|---|---|"]
for tr in ("PSMA", "FDG"):
    for (t, o), v in sorted(((k, v) for k, v in org.items() if k[0] == tr), key=lambda kv: -kv[1])[:8]:
        lines.append(f"| {t} | {o} | {v:.0f} |")
open(f"docs/review_tags{SUFFIX}.md", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
print("wrote", len(cases), "review cases")
