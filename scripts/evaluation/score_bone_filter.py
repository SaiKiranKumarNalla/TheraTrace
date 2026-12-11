"""Score the bone-FP filter: FDG_screen kappa (harm, 1 mL cut, 10 mm margin) before vs after filtering.

Reads drive_sync/eval/discordance.csv (before: harm_discordant_ml_m10) and
drive_sync/eval/bone_filter.csv (after: filtered_discordant_ml_m10). Expert decisions come from
expert_discordant_ml_m10 via petct.eligibility.evaluate, so the rule stays the single source of truth.
Also reports how many expert-true FDG voxels the filter removed (harm check, mL and % of expert FDG TTB).
Writes docs/bone_filter_score.csv. Patient count asserted and printed (ERRORS.md E19).
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")  # petct on path when run from repo root
from petct.eligibility import evaluate
from petct.stats import bootstrap_ci, kappa

DISC = "drive_sync/eval/discordance.csv"
FILT = "drive_sync/eval/bone_filter.csv"
CUT_ML, MARGIN_MM = 1.0, 10  # main eligibility setting


def fdg_screen_eligible(disc_ml: float) -> float:
    """FDG_screen decision (1 = eligible) for one discordant volume (mL) at the main setting."""
    m = dict(psma_suvmax=0.0, min_lesion_suvmax=0.0, n_measurable=1, n_lesions_below_liver=0, liver_suvmean=0.0,
             **{f"discordant_ml_m{k}": (disc_ml if k == MARGIN_MM else 0.0) for k in (5, 10, 15)})
    # FDG_screen has the single discordance criterion; the other keys are placeholders it never reads
    return float(next(r for r in evaluate(m, CUT_ML, MARGIN_MM, therap="all_measurable") if r["rule"] == "FDG_screen")["decision"] == "eligible")


def main():
    d = pd.read_csv(DISC)
    f = pd.read_csv(FILT)
    assert len(d) == 100, f"expected 100 patients in {DISC}, got {len(d)} (E19)"
    assert len(f) == 100, f"expected 100 patients in {FILT}, got {len(f)} (E19) — run bone_fp_filter.py first"
    print(f"patients: {len(d)} (assert 100 OK), bone_filter rows: {len(f)} (assert 100 OK)")

    m = d.merge(f, on="patient", suffixes=("", "_filt"))
    assert len(m) == 100
    expert = np.array([fdg_screen_eligible(v) for v in m.expert_discordant_ml_m10])  # expert decisions, mL
    before = np.array([fdg_screen_eligible(v) for v in m.harm_discordant_ml_m10])  # harmonised model, before filter
    after = np.array([fdg_screen_eligible(v) for v in m.filtered_discordant_ml_m10])  # harmonised model, after filter

    rows = []
    for label, model in (("before_filter", before), ("after_filter", after)):
        point, lo, hi = bootstrap_ci(kappa, expert, model, n=2000, seed=0)  # patient-level 95% CI
        rows.append(dict(scope="fdg_screen_kappa_harm_1ml_10mm", version=label, point=round(point, 4),
                         ci95_lo=round(lo, 4), ci95_hi=round(hi, 4), n=len(expert)))

    removed_expert_ml = float(m.removed_expert_ml.sum())  # expert-true FDG volume removed by the filter (harm check)
    expert_fdg_ml = float(m.expert_fdg_ttb_ml.sum())
    rows.append(dict(scope="removed_expert_true_fdg_ml", version="harm_check", point=round(removed_expert_ml, 4),
                     ci95_lo=np.nan, ci95_hi=np.nan, n=len(m)))
    t = pd.DataFrame(rows)
    t.to_csv("docs/bone_filter_score.csv", index=False)
    print(t.to_string(index=False))
    print(f"expert-true FDG voxels removed: {removed_expert_ml:.3f} mL "
          f"({100 * removed_expert_ml / expert_fdg_ml:.3f}% of expert FDG TTB {expert_fdg_ml:.1f} mL)")
    print("-> docs/bone_filter_score.csv")


if __name__ == "__main__":  # main guard so tests can import fdg_screen_eligible
    main()
