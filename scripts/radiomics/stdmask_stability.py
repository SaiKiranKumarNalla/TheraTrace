"""Radiomics stability to the segmentation mask, from the Kaggle stdmask run (autoPET FDG + PSMA).

Reads drive_sync/eval/kaggle_stdmask/stdmask_radiomics.csv (one row per case x lesion x variant; variants expert /
std41 / std41_erode / std41_dilate). Per tracer and per IBSI class: ICC(3,1) of each feature across
(a) the 3 standardised variants (1-voxel boundary perturbation) and (b) expert vs std41 (re-delineation at 41% SUVmax).
Writes docs/stdmask_stability.csv (per feature) and docs/stdmask_stability.md (summary).
"""
import sys
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from petct.stdmask import icc_3_1  # drops NaN rows (lesions eroded below the 10-voxel floor)

ICC_MIN = 0.75  # same stability threshold as scripts/radiomics/domain_shift.py
d = pd.read_csv("drive_sync/eval/kaggle_stdmask/stdmask_radiomics.csv")
d["tracer"] = np.where(d.case_id.str.startswith("psma"), "PSMA", "FDG")  # case_id prefix encodes the tracer
feats = [c for c in d.columns if c.startswith("original_")]
SETS = {"perturb": ["std41", "std41_erode", "std41_dilate"], "redelineate": ["expert", "std41"]}

rows = []
for tr, g in d.groupby("tracer"):
    for f in feats:
        piv = g.pivot_table(index=["case_id", "lesion_id"], columns="variant", values=f)  # lesions x variants
        r = dict(tracer=tr, feature=f, ibsi_class=f.split("_")[1])
        for name, cols in SETS.items():
            a = piv[cols].dropna().to_numpy()
            r[f"icc_{name}"] = icc_3_1(a) if len(a) >= 2 else np.nan
            r[f"n_{name}"] = len(a)
        rows.append(r)
t = pd.DataFrame(rows); t.to_csv("docs/stdmask_stability.csv", index=False)

summ = (t.assign(stable_perturb=t.icc_perturb >= ICC_MIN, stable_redelin=t.icc_redelineate >= ICC_MIN,
                 stable_both=(t.icc_perturb >= ICC_MIN) & (t.icc_redelineate >= ICC_MIN))
        .groupby(["tracer", "ibsi_class"]).agg(n_features=("feature", "size"), median_icc_perturb=("icc_perturb", "median"),
                                                stable_perturb=("stable_perturb", "sum"), median_icc_redelin=("icc_redelineate", "median"),
                                                stable_redelin=("stable_redelin", "sum"), stable_both=("stable_both", "sum")).round(2).reset_index())
lesions = d[d.variant == "expert"].groupby("tracer").agg(cases=("case_id", "nunique"), lesions=("lesion_id", "size"))
nan_rate = d.groupby(["tracer", "variant"]).original_firstorder_Mean.apply(lambda s: round(s.isna().mean(), 3)).unstack()


def md(df):
    """GitHub Markdown table without the optional tabulate dependency."""
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.itertuples(index=False))


with open("docs/stdmask_stability.md", "w") as f:
    f.write("# Radiomics stability to the mask (Kaggle stdmask run)\n\n"
            "ICC(3,1) per feature; stable = ICC >= 0.75. *perturb* = std41 vs its 1-voxel erosion and dilation; "
            "*redelin* = expert mask vs the 41%-of-SUVmax standardised mask.\n\n## Cohort\n\n" + md(lesions.reset_index()) +
            "\n\n## Share of lesions with no features (empty mask / below 10-voxel floor)\n\n" + md(nan_rate.reset_index()) +
            "\n\n## Per IBSI class\n\n" + md(summ) + "\n")
print(lesions); print(nan_rate); print(summ.to_string(index=False))
print(t.groupby("tracer")[["icc_perturb", "icc_redelineate"]].apply(lambda x: (x >= ICC_MIN).sum()))
