"""Build reporter v2 cases (one per patient x label source) from the anatomy pass and the discordance tables.

Inputs: drive_sync/eval/{discordance,discordance_noextra,anatomy_psma,anatomy_fdg}.csv, drive_sync/mips/*.png.
Output: drive_sync/cases/cases_v2.jsonl, drive_sync/cases/cases_v3.jsonl (+ organ table, fused slices) (lesion-level derived data + MIP path) and
        drive_sync/cases/fp_ids.json ({"<patient>|<source>": [IDs with no expert overlap]}, truth for the physiology test;
        never shown to the model). Only patients finished by the anatomy pass are included.
"""
import json, os, sys
import pandas as pd
sys.path.insert(0, "src")
from petct.report_v2 import build_case, build_case_v3

SOURCES = ("expert", "raw", "harm", "harm_nx")
os.makedirs("drive_sync/cases", exist_ok=True)
disc = pd.read_csv("drive_sync/eval/discordance.csv").set_index("patient")
nx = pd.read_csv("drive_sync/eval/discordance_noextra.csv").drop_duplicates("patient", keep="last").set_index("patient")
ap, af = pd.read_csv("drive_sync/eval/anatomy_psma.csv"), pd.read_csv("drive_sync/eval/anatomy_fdg.csv")
ao = pd.read_csv("drive_sync/eval/anatomy_organs.csv")  # organ background uptake (v3)
f3 = open("drive_sync/cases/cases_v3.jsonl", "w")  # v3 = v2 + organ table + fused slices
n, fps = 0, {}
with open("drive_sync/cases/cases_v2.jsonl", "w") as f:
    for pid in sorted(set(ap.patient)):
        row = pd.concat([disc.loc[pid], nx.loc[pid, [c for c in nx.columns if c.startswith("harm_nx_")]]])  # + harm_nx_* columns
        for src in SOURCES:
            pr = ap[(ap.patient == pid) & (ap.source == src)].to_dict("records")
            fr = af[(af.patient == pid) & (af.source == src)].to_dict("records")
            mip = f"drive_sync/mips/{pid}_{src}.png"
            case = build_case(pid, src, row, pr, fr, mip if os.path.exists(mip) else None)
            f.write(json.dumps(case, allow_nan=False) + "\n"); n += 1
            fused = {tr: (q if os.path.exists(q := f"drive_sync/mips/{pid}_{tr}_fused.png") else None) for tr in ("PSMA", "FDG")}
            c3 = build_case_v3(case, ao[ao.patient == pid].to_dict("records"), pr, fr, fused)
            f3.write(json.dumps(c3, allow_nan=False) + "\n")
            fps[f"{pid}|{src}"] = [r["id"] for r in pr + fr if not r["in_expert"]]
f3.close()
json.dump(fps, open("drive_sync/cases/fp_ids.json", "w"))
print("wrote", n, "cases for", len(set(ap.patient)), "patients")
