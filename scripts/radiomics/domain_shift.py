"""Domain-shift radiomics: autoPET (stdmask run) vs DEEP-PSMA — are missed lesions out-of-domain?

Question: are LesionTracer failures on DEEP-PSMA explained by lesions that look different
from the autoPET training lesions? Inputs:
  - AUTOPET_CSV (env override STDMASK_CSV, default drive_sync/stdmask/stdmask_radiomics.csv):
    the autoPET stdmask Kaggle run — one row per (case_id, lesion_id, variant) with variants
    expert / std41 / std41_erode / std41_dilate, FDG only.
  - DEEP_CSV = drive_sync/eval/deep_psma_radiomics.csv: rows from scripts/radiomics/deep_psma_radiomics.py
    (patient, tracer, lesion, status detected/missed/false_positive, organ, vol_ml, features...).

Analyses:
  1. Stable features: ICC(3,1) across the 4 mask variants per (case_id, lesion_id) in the
     autoPET run (petct.stdmask.icc_3_1), kept when ICC >= 0.75 — the same stability filter
     as the stdmask analysis, so only mask-stable features are compared.
  2. Standardised mean difference (SMD = (mean_a - mean_b) / pooled SD) per stable feature:
     autoPET (std41 rows) vs DEEP-PSMA per tracer (PSMA, FDG), and missed vs detected within
     DEEP-PSMA per tracer. The autoPET side is FDG-only, so the FDG comparison is the clean
     same-tracer one and the PSMA comparison additionally carries the tracer/scanner shift.
  3. Logistic-regression classifier "autoPET vs DEEP-PSMA" on the stable features,
     5-fold patient-grouped CV AUC (StratifiedGroupKFold, seed 42) per tracer.
  4. Per-lesion out-of-domain (OOD) probability for DEEP-PSMA lesions from the same grouped
     CV (cross_val_predict); Mann-Whitney U (one-sided "greater"): is the OOD probability
     higher for missed than for detected lesions?

Outputs: docs/domain_shift.csv (one row per stable feature: icc + 4 SMDs + n) and
docs/domain_shift.md (top-10 shifted features, CV AUC per tracer, missed-vs-detected
Mann-Whitney test). Asserts 100 DEEP-PSMA patients (ERRORS.md E19).

Note: scikit-learn is used here as in scripts/radiomics/radiomics_analysis.py / robustness_ci.py
(it is not yet listed in requirements.txt — flagged to the user separately).
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "src")  # petct on path when run from repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))  # flip_analysis lives in scripts/evaluation/
from flip_analysis import md_table  # reuse the markdown-table renderer
from petct.stdmask import icc_3_1  # ICC(3,1) stability filter (Shrout & Fleiss 1979)

SEED = 42  # AGENTS.md rule 7: explicit seed, default 42
ICC_MIN = 0.75  # stability threshold: keep features with ICC(3,1) >= 0.75 across mask variants
VARIANT = "std41"  # autoPET rows used for values: the standardised mask, same as DEEP-PSMA rows
VARIANTS = ("expert", "std41", "std41_erode", "std41_dilate")  # the 4 mask variants of the stdmask run
AUTOPET_CSV = os.environ.get("STDMASK_CSV", "drive_sync/stdmask/stdmask_radiomics.csv")
DEEP_CSV = "drive_sync/eval/deep_psma_radiomics.csv"
TRACERS = ("PSMA", "FDG")


def stable_features(autopet: pd.DataFrame, icc_min: float = ICC_MIN) -> dict[str, float]:
    """Features stable to the 1-voxel mask perturbation: ICC(3,1) across the 4 variants >= icc_min.

    Args:
        autopet: autoPET stdmask CSV with columns case_id, lesion_id, variant and the
            original_* feature columns (one row per lesion x variant).
        icc_min: ICC(3,1) threshold (default 0.75).
    Returns:
        Dict {feature name: ICC(3,1)} for all features with finite ICC >= icc_min.
        ICC is computed per (case_id, lesion_id) group over the VARIANTS columns
        (NaN rows dropped inside icc_3_1).
    """
    feats = [c for c in autopet.columns if c.startswith("original_")]
    out: dict[str, float] = {}
    for f in feats:
        # rows = lesions, columns = the 4 mask variants -> the rater axis of ICC(3,1)
        piv = autopet.pivot_table(index=["case_id", "lesion_id"], columns="variant", values=f)
        cols = [v for v in VARIANTS if v in piv.columns]
        out[f] = icc_3_1(piv[cols].to_numpy(dtype=float))  # NaN rows dropped inside icc_3_1
    return {f: v for f, v in out.items() if np.isfinite(v) and v >= icc_min}


def smd(a, b) -> float:
    """Standardised mean difference (Cohen's d with pooled SD): (mean(a) - mean(b)) / pooled SD.

    Args:
        a, b: 1-D arrays of feature values in native units; non-finite values are dropped.
    Returns:
        SMD (unitless, sign = a minus b); NaN when either side has < 2 finite values or
        the pooled SD is 0 (SMD undefined for constant features).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    n1, n2 = len(a), len(b)
    if n1 < 2 or n2 < 2:
        return float("nan")
    pooled = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    if pooled == 0.0:
        return float("nan")  # constant on both sides -> SMD undefined, not infinite
    return float((a.mean() - b.mean()) / pooled)


def cv_auc(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = SEED,
           n_splits: int = 5) -> tuple[float, float, np.ndarray]:
    """Patient-grouped 5-fold CV AUC of a logistic-regression classifier, plus OOF probabilities.

    Args:
        X: (n_samples, n_features) feature matrix (already imputed/scaled downstream by the pipeline).
        y: (n_samples,) binary labels (0 = autoPET, 1 = DEEP-PSMA).
        groups: (n_samples,) patient/case ids for GroupKFold — a patient never spans folds.
        seed: CV shuffle seed (default 42, AGENTS.md rule 7).
        n_splits: number of folds (default 5).
    Returns:
        (mean AUC, SD of fold AUCs, out-of-fold predicted probabilities of class 1
        aligned with the rows of X) from cross_val_predict with the same grouped CV.
    """
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
    proba = cross_val_predict(model, X, y, groups=groups, cv=cv, method="predict_proba")[:, 1]
    aucs = []
    for tr, te in cv.split(X, y, groups):  # same folds as cross_val_predict -> honest AUC
        model.fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], model.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs)), float(np.std(aucs)), proba


def _median_impute(Xa: np.ndarray, Xd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Impute NaN feature values with the autoPET cohort median (identical for both sides).

    Args:
        Xa: (n_autopet, n_features) autoPET values; Xd: (n_deep, n_features) DEEP-PSMA values.
    Returns:
        (Xa_filled, Xd_filled): NaN replaced by the per-feature median of Xa
        (0.0 when a feature is all-NaN there), so both sides get the same preprocessing.
    """
    med = np.nanmedian(Xa, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)  # all-NaN feature -> 0 after StandardScaler anyway
    return np.where(np.isfinite(Xa), Xa, med), np.where(np.isfinite(Xd), Xd, med)


def main():
    """Run the domain-shift analysis and write docs/domain_shift.csv + docs/domain_shift.md."""
    deep = pd.read_csv(DEEP_CSV)
    assert deep.patient.nunique() == 100, f"expected 100 patients in {DEEP_CSV}, got {deep.patient.nunique()} (E19)"
    autopet = pd.read_csv(AUTOPET_CSV)
    stab = stable_features(autopet)
    assert stab, f"no stable features (ICC >= {ICC_MIN}) in {AUTOPET_CSV}"
    feats = sorted(stab)
    print(f"patients: {deep.patient.nunique()} (assert 100 OK); stable features (ICC >= {ICC_MIN}): {len(stab)}")

    ap = autopet[autopet.variant == VARIANT].reset_index(drop=True)  # std41 rows = standardised masks
    expert_deep = deep[deep.status.isin(["detected", "missed"])]  # FP rows are model artifacts, not disease

    # --- 2. standardised mean differences per stable feature ------------------
    rows = []
    for f in feats:
        row = {"feature": f, "icc": stab[f], "n_autopet": int(np.isfinite(ap[f]).sum())}
        for tr in TRACERS:
            dtr = expert_deep[expert_deep.tracer == tr]
            row[f"smd_domain_{tr.lower()}"] = smd(ap[f], dtr[f])  # autoPET minus DEEP-PSMA (this tracer)
            row[f"smd_status_{tr.lower()}"] = smd(dtr[dtr.status == "missed"][f],
                                                  dtr[dtr.status == "detected"][f])  # missed minus detected
            row[f"n_deep_{tr.lower()}"] = int(len(dtr))
        rows.append(row)
    smd_cols = [c for c in rows[0] if c.startswith("smd_")]
    out = pd.DataFrame(rows)
    out["max_abs_smd"] = out[smd_cols].abs().max(axis=1)  # rank features by the largest shift
    out = out.sort_values("max_abs_smd", ascending=False).reset_index(drop=True)
    out.to_csv("docs/domain_shift.csv", index=False, float_format="%.3f")
    print(f"SMD table: {len(out)} features -> docs/domain_shift.csv")

    # --- 3. + 4. classifier AUC and missed-vs-detected OOD probability ---------
    auc_rows, mw_rows = [], []
    for tr in TRACERS:
        dtr = expert_deep[expert_deep.tracer == tr].reset_index(drop=True)
        Xa, Xd = _median_impute(ap[feats].to_numpy(float), dtr[feats].to_numpy(float))
        X = np.vstack([Xa, Xd])
        y = np.array([0] * len(Xa) + [1] * len(Xd))  # 0 = autoPET, 1 = DEEP-PSMA
        groups = np.array(list(ap.case_id) + list(dtr.patient))  # patient-grouped CV: no leakage
        mean_auc, sd_auc, proba = cv_auc(X, y, groups)
        auc_rows.append({"tracer": tr, "auc_mean": round(mean_auc, 3), "auc_sd": round(sd_auc, 3),
                         "n_autopet": len(Xa), "n_deep": len(Xd)})
        dtr["ood_proba"] = proba[len(Xa):]  # OOD probability per DEEP-PSMA lesion (OOF)
        p_mis = dtr.loc[dtr.status == "missed", "ood_proba"].to_numpy()
        p_det = dtr.loc[dtr.status == "detected", "ood_proba"].to_numpy()
        if len(p_mis) and len(p_det):
            U, p = mannwhitneyu(p_mis, p_det, alternative="greater")  # H1: missed > detected
        else:
            U, p = float("nan"), float("nan")  # one side empty -> the test is undefined, not 0
        mw_rows.append({"tracer": tr, "U": float(U), "p": float(p),
                        "median_ood_missed": round(float(np.median(p_mis)), 3) if len(p_mis) else float("nan"),
                        "median_ood_detected": round(float(np.median(p_det)), 3) if len(p_det) else float("nan"),
                        "n_missed": int(len(p_mis)), "n_detected": int(len(p_det))})
        print(f"{tr}: CV AUC {mean_auc:.3f} +/- {sd_auc:.3f}; Mann-Whitney U={U:.0f} p={p:.4g} "
              f"(missed n={len(p_mis)} vs detected n={len(p_det)})")

    # --- docs/domain_shift.md --------------------------------------------------
    md = ["# Domain shift: autoPET (stdmask run) vs DEEP-PSMA", ""]
    md.append(f"Question: are LesionTracer misses on DEEP-PSMA explained by lesions that look "
              f"different from the autoPET training lesions?")
    md.append("")
    md.append(f"- stable features (ICC(3,1) >= {ICC_MIN} across the 4 autoPET mask variants): **{len(stab)}**")
    md.append(f"- DEEP-PSMA patients: **{deep.patient.nunique()}** (assert 100 OK, E19); "
              f"lesion rows used: {len(expert_deep)} detected/missed "
              f"({int((deep.status == 'false_positive').sum())} false_positive rows excluded — model artifacts, not disease)")
    md.append(f"- autoPET side: {len(ap)} std41 rows from `{AUTOPET_CSV}` (FDG-only run; the FDG "
              f"comparison is same-tracer, the PSMA one also carries tracer/scanner shift)")
    md.append("")
    md.append("## Top-10 shifted features (by max |SMD|; SMD = (mean_a - mean_b) / pooled SD)")
    md.append("")
    md += md_table(out.head(10).set_index("feature")[
        ["icc", "smd_domain_psma", "smd_domain_fdg", "smd_status_psma", "smd_status_fdg",
         "max_abs_smd"]], "feature")  # index_name = the feature column set as index
    md.append("")
    md.append("smd_domain_* = autoPET minus DEEP-PSMA (this tracer); smd_status_* = missed minus detected.")
    md.append("")
    md.append("## Classifier: autoPET vs DEEP-PSMA (logistic regression on stable features, "
              "5-fold patient-grouped CV, seed 42)")
    md.append("")
    md += md_table(pd.DataFrame(auc_rows).set_index("tracer"), "tracer")
    md.append("")
    md.append("## Missed vs detected: out-of-domain probability (Mann-Whitney U, one-sided 'greater')")
    md.append("")
    md += md_table(pd.DataFrame(mw_rows).set_index("tracer"), "tracer")
    md.append("")
    for r in mw_rows:
        verdict = ("missed lesions are significantly MORE out-of-domain (p < 0.05)"
                   if r["p"] < 0.05 else "no significant difference (p >= 0.05)")
        md.append(f"- {r['tracer']}: p = {r['p']:.4g} -> {verdict}.")
    md.append("")
    Path("docs/domain_shift.md").write_text("\n".join(md) + "\n")
    print("docs/domain_shift.md written")


if __name__ == "__main__":  # main guard so the pure helpers (stable_features, smd, cv_auc) stay importable
    main()
