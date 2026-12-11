"""Build the MedGemma reporter inputs: one report table per patient x label source (expert / raw / harm).

Inputs (all derived, no imaging): drive_sync/eval/discordance.csv (patient measurements), drive_sync/eval/psma_lesions.csv
(per-lesion PSMA volume, SUVmax, longest in-plane axis), docs/eligibility_traces.jsonl (rules trace, 1 mL / 10 mm).
Output: docs/report_inputs.jsonl, rows {"patient", "source", "table"} with table = build_report_table(...).
Known gaps, stated in the table itself rather than invented: no organ per lesion (regions -> None), no SUVpeak,
no short axis, no FDG lesion rows, no radiomics (heterogeneity "n/a").
"""
import json, sys
import pandas as pd
sys.path.insert(0, "src")
from petct.report_features import build_report_table

SOURCES = ("expert", "raw", "harm")
disc = pd.read_csv("drive_sync/eval/discordance.csv").set_index("patient")
les = pd.read_csv("drive_sync/eval/psma_lesions.csv").rename(columns={"suvmax": "suv_max", "lesion": "lesion_id",
                                                                       "long_axis_inplane_mm": "long_axis_mm"})
les["short_axis_mm"] = float("nan")  # not measured -> None in the table, so the model has nothing to quote
les["tracer"] = "PSMA"
traces = {(t["patient"], t["source"]): t["rules"] for t in map(json.loads, open("docs/eligibility_traces.jsonl"))}
assert len(disc) == 100, "expected 100 patients (ERRORS.md E19)"

n = 0
with open("docs/report_inputs.jsonl", "w") as f:
    for pid, r in disc.iterrows():
        for src in SOURCES:
            L = les[(les.patient == pid) & (les.source == src)].drop(columns=["patient", "source"])
            prow = {"psma_suvmax": r[f"{src}_psma_suvmax"], "psma_ttb_ml": r[f"{src}_psma_ttb_ml"],
                    "fdg_ttb_ml": r[f"{src}_fdg_ttb_ml"], "liver_suvmean": r["psma_liver_suvmean"],
                    "discordant_ml_m10": r[f"{src}_discordant_ml_m10"]}
            t = build_report_table(L, prow, traces[(pid, src)])
            t["patient"]["disease_pattern"]["regions"] = None  # no organ labels per lesion: do not let the
            # builder's "unknown -> visceral" fallback claim every lesion is visceral
            f.write(json.dumps({"patient": pid, "source": src, "table": t}, allow_nan=False) + "\n"); n += 1
print("wrote", n, "rows")
