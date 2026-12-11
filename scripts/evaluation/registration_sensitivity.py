"""Registration-quality sensitivity: do the discordance metrics and FDG_screen kappa hold on well-registered patients?

Subsets of the 100 patients by organ_dice (FDG->PSMA organ-mask Dice, unitless): all patients,
>= 0.65 and >= 0.70. Metrics per subset (harm source, 1 mL cut, 10 mm margin): discordant-volume
ICC(log1p) and median bias (mL) of harm vs expert, and FDG_screen kappa (harm vs expert), each with
a 95% patient-bootstrap CI via petct.stats. Writes docs/registration_sensitivity.csv.
Patient count is asserted and printed (ERRORS.md E19).
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")  # petct on path when run from repo root
from petct.eligibility import evaluate
from petct.stats import bootstrap_ci, icc_3_1, kappa, median_bias

DISC = "drive_sync/eval/discordance.csv"
CUT_ML, MARGIN_MM = 1.0, 10  # main eligibility setting

SUBSETS = [("all", lambda d: d), ("organ_dice>=0.65", lambda d: d[d.organ_dice >= 0.65]),
           ("organ_dice>=0.70", lambda d: d[d.organ_dice >= 0.70])]  # stricter registration keeps fewer patients


def meas(r, src):
    """Measurement dict for eligibility.evaluate from one discordance.csv row (volumes mL, SUV SUVbw g/mL)."""
    return dict(psma_suvmax=r[f"{src}_psma_suvmax"], min_lesion_suvmax=r[f"{src}_min_lesion_suvmax"],
                n_measurable=r[f"{src}_n_measurable"], n_lesions_below_liver=r[f"{src}_n_lesions_below_liver"],
                liver_suvmean=r["psma_liver_suvmean"],
                **{f"discordant_ml_m{k}": r[f"{src}_discordant_ml_m{k}"] for k in (5, 10, 15)})


def main():
    d = pd.read_csv(DISC)
    assert len(d) == 100, f"expected 100 patients in {DISC}, got {len(d)} (E19)"  # guard against partial syncs
    print(f"patients: {len(d)} (assert 100 OK)")

    rows = []
    for name, sel in SUBSETS:
        s = sel(d)  # subset of patients; n reported per subset
        e = s.expert_discordant_ml_m10.to_numpy()  # expert discordant volume, mL, 10 mm margin
        m = s.harm_discordant_ml_m10.to_numpy()  # harmonised model discordant volume, mL
        expert_dec = np.array([next(r for r in evaluate(meas(r, "expert"), CUT_ML, MARGIN_MM, therap="all_measurable")
                                    if r["rule"] == "FDG_screen")["decision"] == "eligible" for _, r in s.iterrows()], dtype=float)
        harm_dec = np.array([next(r for r in evaluate(meas(r, "harm"), CUT_ML, MARGIN_MM, therap="all_measurable")
                                  if r["rule"] == "FDG_screen")["decision"] == "eligible" for _, r in s.iterrows()], dtype=float)
        for metric, fn, *arrays in [
            ("discordant_icc_log1p_harm", icc_3_1, np.column_stack([np.log1p(e), np.log1p(m)])),  # log1p: mL volumes skewed
            ("discordant_bias_ml_harm", median_bias, m, e),  # median (harm - expert) in mL
            ("kappa_fdg_screen_harm", kappa, expert_dec, harm_dec),  # 1 = eligible
        ]:
            point, lo, hi = bootstrap_ci(fn, *arrays, n=2000, seed=0)  # patient-level 95% CI
            rows.append(dict(subset=name, n=len(s), metric=metric, point=round(point, 4),
                             ci95_lo=round(lo, 4), ci95_hi=round(hi, 4)))

    t = pd.DataFrame(rows)
    t.to_csv("docs/registration_sensitivity.csv", index=False)
    print(t.to_string(index=False))
    print("-> docs/registration_sensitivity.csv")


if __name__ == "__main__":  # main guard so the module is importable without running
    main()
