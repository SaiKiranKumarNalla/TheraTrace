"""Score the no-extra-region ablation (oracle FP filter) with the same eligibility rules as score_eligibility.py.

Reads drive_sync/eval/discordance.csv (original model labels) and drive_sync/eval/discordance_noextra.csv
(model components with no expert overlap removed). Writes docs/noextra_ablation.csv and docs/noextra_ablation.md:
expert-vs-model agreement, kappa and flips per rule for raw/harm (original) vs raw_nx/harm_nx (ablated),
on the same patient set. Main setting 1 mL / 10 mm, plus the full 3x3 sensitivity grid in the CSV.
"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from petct.eligibility import evaluate

orig = pd.read_csv("drive_sync/eval/discordance.csv")  # original model measurements (raw, harm)
nx = pd.read_csv("drive_sync/eval/discordance_noextra.csv").drop_duplicates("patient", keep="last")  # resumable file may hold repeats
d = orig.merge(nx[["patient"] + [c for c in nx.columns if c.startswith(("raw_nx_", "harm_nx_"))]], on="patient")  # same patients only
assert len(d) == 100, f"expected 100 patients, got {len(d)} (ERRORS.md E19)"  # cohort-size guard


def meas(r, src):
    """Map one row's columns for label source `src` to the evaluate() measurement dict (SUVbw, mL)."""
    return dict(psma_suvmax=r[f"{src}_psma_suvmax"], min_lesion_suvmax=r[f"{src}_min_lesion_suvmax"],
                n_measurable=r[f"{src}_n_measurable"], n_lesions_below_liver=r[f"{src}_n_lesions_below_liver"],
                liver_suvmean=r["psma_liver_suvmean"], **{f"discordant_ml_m{k}": r[f"{src}_discordant_ml_m{k}"] for k in (5, 10, 15)})


def kappa(a, b):
    """Unweighted Cohen kappa for two boolean vectors (same formula as score_eligibility.py)."""
    a, b = np.asarray(a, float), np.asarray(b, float); po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")  # undefined when both raters are constant


def md(df, index=True):
    """Render a DataFrame as a GitHub Markdown table without the optional tabulate dependency."""
    df = df.reset_index() if index else df
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.itertuples(index=False))


SRCS = ("expert", "raw", "harm", "raw_nx", "harm_nx")
rows = []
for cut in (0.5, 1.0, 5.0):
    for margin in (5, 10, 15):
        dec = {s: [{x["rule"]: x["decision"] == "eligible" for x in evaluate(meas(r, s), cut, margin, therap="all_measurable")} for _, r in d.iterrows()] for s in SRCS}
        for rule in ("TheraP", "VISION", "FDG_screen"):
            e = [x[rule] for x in dec["expert"]]
            for s in SRCS[1:]:
                m = [x[rule] for x in dec[s]]
                rows.append(dict(rule=rule, source=s, cut_ml=cut, margin_mm=margin, n=len(e), expert_eligible=sum(e), model_eligible=sum(m),
                                 agreement=np.mean(np.array(e) == np.array(m)), kappa=kappa(e, m),
                                 flips_to_ineligible=sum(a and not b for a, b in zip(e, m)), flips_to_eligible=sum(b and not a for a, b in zip(e, m))))
t = pd.DataFrame(rows).round(3); t.to_csv("docs/noextra_ablation.csv", index=False)
main = t[(t.cut_ml == 1.0) & (t.margin_mm == 10)].drop(columns=["cut_ml", "margin_mm"])
disc = pd.DataFrame({s: [d[f"{s}_discordant_ml_m10"].median(), (d[f"{s}_discordant_ml_m10"] - d["expert_discordant_ml_m10"]).abs().median()]
                     for s in SRCS}, index=["median discordant mL (10 mm)", "median |model - expert| mL"]).round(1)
grid = t.groupby(["source", "rule"]).flips_to_ineligible.sum().add(t.groupby(["source", "rule"]).flips_to_eligible.sum()).unstack()
with open("docs/noextra_ablation.md", "w") as f:
    f.write("# Ablation: remove model regions with no expert overlap (oracle false-positive filter)\n\n"
            "n = 100 patients. `raw`/`harm` = original model labels; `_nx` = same labels with every 26-connected component that "
            "does not touch the expert mask deleted. Missed disease is untouched, so remaining flips come from misses or boundary differences.\n\n"
            "## Main setting (1 mL cut-off, 10 mm margin)\n\n" + md(main, False) +
            "\n\n## Discordant FDG volume\n\n" + md(disc) +
            "\n\n## Total flips summed over the 9 sensitivity settings\n\n" + md(grid) + "\n")
print(main.to_string(index=False)); print(disc.to_string()); print(grid.to_string())
