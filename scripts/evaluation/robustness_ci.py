"""CPU robustness pass: every headline metric with a patient-level 95% bootstrap CI.

Reads drive_sync/eval/discordance.csv (100 patients), drive_sync/eval/deep_psma_scan_metrics_v2.csv
(200 scans) and drive_sync/eval/psma_lesions.csv; writes docs/ci_table.csv and docs/ci_table.md
(one row per metric). Patient/scan counts are asserted and printed (ERRORS.md E19: a partial
input silently changed results once).

Metrics: per-tracer Dice (raw/harmonised), per-scan detection rate, PSMA TTB Spearman,
discordant-volume ICC(log1p) and median bias (mL), and kappa for TheraP (RECIST-like
measurable definition, as in scripts/evaluation/therap_sensitivity.py), VISION and FDG_screen at the
main setting (1 mL cut, 10 mm margin), raw and harmonised.
"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")  # petct on path when run from repo root (as in score_eligibility.py)
from petct.eligibility import evaluate
from petct.stats import bootstrap_ci, icc_3_1, kappa, median_bias, spearman

DISC = "drive_sync/eval/discordance.csv"
SCANS = "drive_sync/eval/deep_psma_scan_metrics_v2.csv"
LESIONS = "drive_sync/eval/psma_lesions.csv"
CUT_ML, MARGIN_MM = 1.0, 10  # main eligibility setting (as in score_eligibility.py)


def meas(r, src):
    """Measurement dict for eligibility.evaluate from one discordance.csv row.

    Args:
        r: one row (pandas Series) of discordance.csv.
        src: "expert", "raw" or "harm" — prefix of the per-source columns.
    Returns:
        dict with the keys evaluate() expects; volumes in mL, SUV in SUVbw g/mL.
    """
    return dict(psma_suvmax=r[f"{src}_psma_suvmax"], min_lesion_suvmax=r[f"{src}_min_lesion_suvmax"],
                n_measurable=r[f"{src}_n_measurable"], n_lesions_below_liver=r[f"{src}_n_lesions_below_liver"],
                liver_suvmean=r["psma_liver_suvmean"],
                **{f"discordant_ml_m{k}": r[f"{src}_discordant_ml_m{k}"] for k in (5, 10, 15)})


def therap_recist(d, L):
    """TheraP decisions with the RECIST-like measurable-lesion definition from therap_sensitivity.py.

    Measurable = up to 5 lesions with in-plane long axis >= 10 mm; eligible = max lesion
    SUVmax >= 20 AND all measurable SUVmax >= 10 AND discordant < 1 mL (10 mm margin).

    Args:
        d: discordance.csv DataFrame (patient index or column).
        L: psma_lesions.csv DataFrame (patient, source, vol_ml, suvmax, long_axis_inplane_mm).
    Returns:
        dict src -> pd.Series indexed by patient with bool eligible.
    """
    disc = d.set_index("patient")
    out = {}
    for src in ("expert", "raw", "harm"):
        s = {}
        for p in d.patient:
            x = L[(L.patient == p) & (L.source == src)]
            m = x[x.long_axis_inplane_mm >= 10].nlargest(5, "long_axis_inplane_mm")  # <= 5 targets, RECIST-like
            s[p] = bool(len(m) and x.suvmax.max() >= 20 and m.suvmax.min() >= 10
                        and disc.loc[p, f"{src}_discordant_ml_m{MARGIN_MM}"] < CUT_ML)
        out[src] = pd.Series(s)
    return out


def rule_decisions(d, rule):
    """Boolean eligibility decisions per source for one rule of eligibility.evaluate at the main setting."""
    dec = {src: np.array([next(r for r in evaluate(meas(r, src), CUT_ML, MARGIN_MM, therap="all_measurable")
                                if r["rule"] == rule)["decision"] == "eligible" for _, r in d.iterrows()], dtype=float)
           for src in ("expert", "raw", "harm")}
    return dec


def main():
    d = pd.read_csv(DISC)
    scans = pd.read_csv(SCANS)
    L = pd.read_csv(LESIONS)
    assert len(d) == 100, f"expected 100 patients in {DISC}, got {len(d)} (E19)"  # guard against partial syncs
    assert len(scans) == 200, f"expected 200 scans in {SCANS}, got {len(scans)} (E19)"
    assert d.patient.nunique() == 100 and L.patient.nunique() == 100, "patient ids not unique/complete (E19)"
    print(f"patients: {len(d)} (assert 100 OK), scans: {len(scans)} (assert 200 OK)")

    rows = []

    def add(metric, fn, *arrays):
        """Append one metric row: point estimate plus 95% patient-bootstrap CI via petct.stats."""
        point, lo, hi = bootstrap_ci(fn, *arrays, n=2000, seed=0)
        rows.append(dict(metric=metric, point=round(point, 4), ci95_lo=round(lo, 4), ci95_hi=round(hi, 4), n=len(arrays[0])))

    for tr in ("FDG", "PSMA"):  # per-scan Dice per tracer, raw and harmonised (unitless)
        for src in ("raw", "harm"):
            add(f"dice_{tr.lower()}_{src}", np.median, d[f"dice_{src}_{tr}"].to_numpy())

    def rate_mean(x):
        """Mean detection rate over patients with >= 1 expert lesion; NaN if none (skipped by bootstrap)."""
        x = x[~np.isnan(x)]  # drop patients whose rate is undefined (0 expert lesions)
        return float(x.mean()) if len(x) else float("nan")

    for tr in ("FDG", "PSMA"):  # per-patient detection rate = detected lesions / expert lesions, averaged over patients
        g = scans[scans.tracer == tr].groupby("patient").agg(det=("gt_detected", "sum"), les=("gt_lesions", "sum"))
        rate = np.where(g.les > 0, g.det / g.les, np.nan)  # patients without expert lesions: undefined rate, skipped
        add(f"detection_rate_{tr.lower()}", rate_mean, np.asarray(rate))

    for src in ("raw", "harm"):  # PSMA total tumour burden (mL) rank correlation vs expert
        add(f"psma_ttb_spearman_{src}", spearman, d.expert_psma_ttb_ml.to_numpy(), d[f"{src}_psma_ttb_ml"].to_numpy())

    for src in ("raw", "harm"):  # discordant FDG+/PSMA- volume at 10 mm margin, mL
        e = d.expert_discordant_ml_m10.to_numpy()
        m = d[f"{src}_discordant_ml_m10"].to_numpy()
        add(f"discordant_icc_log1p_{src}", icc_3_1, np.column_stack([np.log1p(e), np.log1p(m)]))  # log1p: mL volumes are skewed
        add(f"discordant_bias_ml_{src}", median_bias, m, e)  # median (model - expert) in mL

    recist = therap_recist(d, L)
    for src in ("raw", "harm"):  # kappa of eligibility decisions (1 = eligible), 1 mL cut, 10 mm margin
        add(f"kappa_therap_recist_{src}", kappa, recist["expert"].to_numpy(dtype=float), recist[src].to_numpy(dtype=float))
    for rule in ("VISION", "FDG_screen"):
        dec = rule_decisions(d, rule)
        for src in ("raw", "harm"):
            add(f"kappa_{rule.lower()}_{src}", kappa, dec["expert"], dec[src])

    t = pd.DataFrame(rows)
    t.to_csv("docs/ci_table.csv", index=False)
    md = ["# Robustness metrics with 95% bootstrap CI (patients, n=100; scans n=200)", "",
          "| metric | point | ci95_lo | ci95_hi | n |", "|---|---|---|---|---|"]
    md += [f"| {r.metric} | {r.point} | {r.ci95_lo} | {r.ci95_hi} | {r.n} |" for r in t.itertuples()]
    open("docs/ci_table.md", "w").write("\n".join(md) + "\n")
    print(t.to_string(index=False))


if __name__ == "__main__":  # main guard so tests can import the helpers above
    main()
