"""Do patients whose eligibility changes (criteria on expert labels vs on harmonised model labels) differ in segmentation
metrics from patients where it does not? Per criteria set (harmonised model, 1 mL, 10 mm), compares the two groups on
Dice, detection, FP/FN volume, lesion counts, burden, registration quality and closeness to the decision threshold.
Mann-Whitney U, two-sided, Holm-corrected within each criteria set. Output: docs/disagreement_patterns.csv/.md."""
import json
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu

D = pd.read_csv("drive_sync/eval/discordance.csv").set_index("patient")
M = pd.read_csv("drive_sync/eval/deep_psma_scan_metrics_v2.csv")
assert D.shape[0] == 100 and M.shape[0] == 200, (D.shape, M.shape)  # E19 guard
W = M.pivot(index="patient", columns="tracer",
            values=["dice", "fp_ml", "fn_ml", "gt_ml", "gt_lesions", "gt_detected", "fp_lesions"])
W.columns = [f"{a}_{b}" for a, b in W.columns]
for tr in ("FDG", "PSMA"):
    W[f"detect_rate_{tr}"] = W[f"gt_detected_{tr}"] / W[f"gt_lesions_{tr}"].replace(0, np.nan)
X = W.join(D[["organ_dice", "dice_harm_FDG", "dice_harm_PSMA", "expert_discordant_ml_m10", "psma_liver_suvmean"]])
# distance of the expert FDG+/PSMA- volume from the 1 mL cut-off: small = borderline case (log scale, mL)
X["disc_log_distance_from_1ml"] = np.abs(np.log10(X["expert_discordant_ml_m10"] + 0.01) - np.log10(1.0))

dec = {}
for l in open("docs/eligibility_traces.jsonl"):
    r = json.loads(l)
    for x in r["rules"]: dec[(r["patient"], r["source"], x["rule"])] = x["decision"]
feats = {"Dice FDG (model as is)": "dice_FDG", "Dice PSMA (model as is)": "dice_PSMA",
         "Dice FDG (harmonised)": "dice_harm_FDG", "Dice PSMA (harmonised)": "dice_harm_PSMA",
         "lesions detected FDG": "detect_rate_FDG", "lesions detected PSMA": "detect_rate_PSMA",
         "extra volume FDG (mL)": "fp_ml_FDG", "missed volume FDG (mL)": "fn_ml_FDG",
         "extra volume PSMA (mL)": "fp_ml_PSMA", "missed volume PSMA (mL)": "fn_ml_PSMA",
         "extra lesions FDG": "fp_lesions_FDG", "expert lesions FDG": "gt_lesions_FDG", "expert lesions PSMA": "gt_lesions_PSMA",
         "expert FDG burden (mL)": "gt_ml_FDG", "expert PSMA burden (mL)": "gt_ml_PSMA",
         "expert FDG+/PSMA- (mL)": "expert_discordant_ml_m10", "closeness to 1 mL cut-off (log10 distance)": "disc_log_distance_from_1ml",
         "registration quality (organ Dice)": "organ_dice"}
rows = []
for rule in ("FDG_screen", "VISION", "TheraP"):
    flip = pd.Series({p: dec[(p, "expert", rule)] != dec[(p, "harm", rule)] for p in X.index})
    res = []
    for name, col in feats.items():
        a, b = X.loc[flip, col].dropna(), X.loc[~flip, col].dropna()
        p = mannwhitneyu(a, b).pvalue if len(a) > 2 and len(b) > 2 else np.nan
        res.append(dict(criteria=rule, metric=name, n_disagree=len(a), n_agree=len(b),
                        median_disagree=round(a.median(), 3), median_agree=round(b.median(), 3), p=p))
    r = pd.DataFrame(res).sort_values("p")
    m = r["p"].notna().sum()  # Holm step-down correction within this criteria set
    r["p_holm"] = np.minimum(1, np.maximum.accumulate((m - np.arange(len(r))) * r["p"].fillna(1))).round(4)
    rows.append(r)
out = pd.concat(rows); out["p"] = out["p"].round(4)
out.to_csv("docs/disagreement_patterns.csv", index=False)
with open("docs/disagreement_patterns.md", "w") as f:
    f.write("# Disagreeing vs agreeing patients (harmonised model): medians, Mann-Whitney, Holm-corrected\n\n")
    for rule, g in out.groupby("criteria", sort=False):
        f.write(f"## {rule} (disagree n={g.n_disagree.iloc[0]}, agree n={g.n_agree.iloc[0]})\n\n"
                + "| metric | median, disagree | median, agree | p (Holm) |\n|---|---|---|---|\n"
                + "".join(f"| {r.metric} | {r.median_disagree} | {r.median_agree} | {r.p_holm} |\n" for r in g.itertuples()) + "\n")
print(out[out.p_holm < 0.05].to_string(index=False)); print("patients:", X.shape[0])
