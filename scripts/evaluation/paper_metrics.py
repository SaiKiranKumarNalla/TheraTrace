"""Quantitative metrics for the preprint, each with a 95% CI, computed only from outputs already on disk.

Purpose: one reproducible place for every headline number defined in the manuscript's "Metrics" subsection.
No imaging data are read (AGENTS.md rule 6): only per-patient / per-lesion tables and JSONL case files.

Inputs (all derived):
  drive_sync/eval/discordance.csv        per-patient volumes (mL), SUVmax (g/mL), Dice, expert / raw / harmonised
  drive_sync/eval/lesion_level.csv       per-lesion matched / missed / extra status, volume (mL), SUVmax (g/mL)
  drive_sync/cases/cases_v3.jsonl        rule outputs on expert outlines (rules v2.1, reference arm)
  drive_sync/cases/pipeline.jsonl        rule outputs on harmonised AI outlines (rules v2.1)
  drive_sync/cases/reports_pipeline_26b.jsonl   MedGemma full reports (prompt 4.0)
  docs/eval_qc.csv                       per-patient segmentation failures, discordant rules, trigger flags
  docs/decision_margin.csv               near / far strata per patient and rule (rules v2.0, post hoc)
  docs/q2_*.csv                          TheraTrace-Check error counts per report
  docs/eligibility_agreement.csv, docs/discordant_volume_agreement.csv, docs/registration_sensitivity.csv,
  docs/therap_measurable_sensitivity.csv  robustness analyses (passed through, labelled by source file)
Outputs: docs/paper_metrics.json (machine-readable) and docs/paper_metrics.md (human-readable).
Usage: .venv/bin/python scripts/evaluation/paper_metrics.py
"""
import json  # JSONL inputs and JSON output
import math  # sqrt for Wilson intervals
import sys  # sys.path for the src/ package

import numpy as np  # arrays and bootstrap resampling
import pandas as pd  # tabular inputs
from scipy import stats as sps  # t quantiles, hypergeometric and Fisher tests (scipy is in requirements.txt)

sys.path.insert(0, "src")  # make the petct package importable when run from the repo root
from petct.check import check_decisions  # noqa: E402  the same decision checker used by TheraTrace-Check
from petct.runlog import get_logger  # noqa: E402  project logger (AGENTS.md rule 3)

log = get_logger(__name__, "paper_metrics")  # logs/paper_metrics.log plus console
SEED = 42  # bootstrap seed (AGENTS.md rule 7)
N_BOOT = 2000  # bootstrap resamples; enough for stable 2.5/97.5 percentiles
RULES = ["TheraP", "VISION", "FDG_screen"]  # rule identifiers as stored in the traces
CHECKER_SAMPLE = (27, 37)  # confirmed / all flagged checker errors in the 100 full reports (full manual audit)


# ------------------------------------------------------------------ generic statistics ------------------------------------------------------------------
def wilson(k, n, z=1.96):
    """Wilson score interval for a binomial proportion.

    Args:
        k: number of successes (int, 0 <= k <= n).
        n: number of trials (int).
        z: normal quantile; 1.96 gives a 95% interval.
    Returns:
        dict with k, n, p (proportion) and lo, hi (proportions in [0, 1]); p, lo, hi are None when n == 0.
    """
    if n == 0:  # proportion undefined (e.g. PPV of a trigger that flags nobody)
        return {"k": int(k), "n": 0, "p": None, "lo": None, "hi": None}
    p = k / n  # point estimate
    den = 1 + z * z / n  # Wilson denominator
    c = (p + z * z / (2 * n)) / den  # interval centre (shrunk towards 0.5)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den  # half-width
    return {"k": int(k), "n": int(n), "p": round(p, 4), "lo": round(max(0.0, c - h), 4), "hi": round(min(1.0, c + h), 4)}


def boot(fn, n_rows, seed=SEED, n=N_BOOT):
    """Percentile bootstrap over patients (rows) for any statistic of a row-index array.

    Args:
        fn: callable taking an integer index array (patients drawn) and returning a float (NaN allowed).
        n_rows: number of patients (rows) to resample from.
        seed: RNG seed (explicit for reproducibility).
        n: number of resamples.
    Returns:
        dict with point (statistic on all rows), lo, hi (2.5th / 97.5th percentiles of valid resamples), n_valid.
    """
    rng = np.random.default_rng(seed)  # seeded generator: identical CIs on every run
    point = float(fn(np.arange(n_rows)))  # statistic on the full cohort
    vals = [fn(rng.integers(0, n_rows, n_rows)) for _ in range(n)]  # resample patients with replacement
    vals = np.array([v for v in vals if np.isfinite(v)])  # drop undefined resamples (e.g. kappa with one class)
    lo, hi = (np.percentile(vals, [2.5, 97.5]) if len(vals) else (np.nan, np.nan))  # percentile interval
    return {"point": round(point, 4), "lo": round(float(lo), 4), "hi": round(float(hi), 4), "n_valid": int(len(vals))}


def kappa(a, b):
    """Unweighted Cohen kappa for two categorical or binary vectors.

    Args:
        a, b: equal-length arrays of class labels (0/1 or strings such as eligible/ineligible/indeterminate).
    Returns:
        kappa as float; NaN when expected agreement is 1 (a single class in both).
    """
    a, b = np.asarray(a), np.asarray(b)  # array copies preserving dtype
    cats = sorted(set(a.tolist()) | set(b.tolist()))  # union of observed classes
    po = float((a == b).mean())  # observed agreement
    pe = sum(float((a == c).mean()) * float((b == c).mean()) for c in cats)  # chance agreement from marginals
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")  # kappa undefined when chance agreement is perfect


def nonparam_loa(ai, ex, ratio=False):
    """Non-parametric limits of agreement (2.5th and 97.5th percentiles) with bootstrap 95% CIs.

    Args:
        ai: AI-derived values (mL or g/mL), one per patient.
        ex: expert-derived values, same units and order.
        ratio: if True, compute AI / expert ratios (excluding zeros); otherwise compute AI - expert differences.
    Returns:
        dict with n, median, p2_5, p97_5 (each a bootstrap dict with point, lo, hi).
    """
    ai, ex = np.asarray(ai, float), np.asarray(ex, float)  # numeric arrays
    keep = (ai > 0) & (ex > 0) if ratio else np.ones(len(ai), bool)  # ratio needs positive values
    d = (ai[keep] / ex[keep]) if ratio else (ai - ex)  # per-patient ratios or differences
    return {"n": int(len(d)),
            "median": boot(lambda i, d=d: np.median(d[i]), len(d)),  # robust central tendency
            "p2_5": boot(lambda i, d=d: np.percentile(d[i], 2.5), len(d)),  # lower 95% non-parametric limit
            "p97_5": boot(lambda i, d=d: np.percentile(d[i], 97.5), len(d))}  # upper 95% non-parametric limit


def bland_altman(ai, ex, log_scale):
    """Bland-Altman bias and 95% limits of agreement (LoA) with approximate CIs (Bland & Altman 1986).

    Args:
        ai: AI-derived values (mL or g/mL), one per patient.
        ex: expert-derived values, same units and order.
        log_scale: if True, differences are log10(ai) - log10(ex) and results are back-transformed to ratios
            (AI / expert); patients with a zero value on either side are excluded and counted.
    Returns:
        dict with n, n_excluded, scale, bias, loa_lo, loa_hi and their 95% CIs (bias_ci, loa_lo_ci, loa_hi_ci).
        On the log scale all values are ratios; on the absolute scale they are in the input unit.
    """
    ai, ex = np.asarray(ai, float), np.asarray(ex, float)  # numeric arrays
    keep = (ai > 0) & (ex > 0) if log_scale else np.ones(len(ai), bool)  # log needs positive values
    d = np.log10(ai[keep]) - np.log10(ex[keep]) if log_scale else ai - ex  # per-patient differences
    n = len(d)  # patients analysed
    m, s = d.mean(), d.std(ddof=1)  # bias and SD of the differences
    t = sps.t.ppf(0.975, n - 1)  # t quantile for the 95% CIs
    se_b, se_l = s / math.sqrt(n), s * math.sqrt(3 / n)  # SE of bias and (approximate) SE of each limit
    lo, hi = m - 1.96 * s, m + 1.96 * s  # limits of agreement
    tr = (lambda v: round(10 ** v, 3)) if log_scale else (lambda v: round(v, 3))  # back-transform to ratios if needed
    return {"n": n, "n_excluded": int((~keep).sum()), "scale": "ratio AI/expert (log10)" if log_scale else "absolute",
            "bias": tr(m), "bias_ci": [tr(m - t * se_b), tr(m + t * se_b)],
            "loa_lo": tr(lo), "loa_lo_ci": [tr(lo - t * se_l), tr(lo + t * se_l)],
            "loa_hi": tr(hi), "loa_hi_ci": [tr(hi - t * se_l), tr(hi + t * se_l)]}


# ------------------------------------------------------------------ inputs ------------------------------------------------------------------
def load():
    """Read every input table once.

    Returns:
        dict of DataFrames / dicts keyed by short names (see module docstring for sources).
    Raises:
        AssertionError: if the per-patient tables do not hold exactly 100 patients (guard against partial syncs, E19).
    """
    disc = pd.read_csv("drive_sync/eval/discordance.csv").set_index("patient")  # per-patient measurements
    les = pd.read_csv("drive_sync/eval/lesion_level.csv")  # per-lesion status
    exp = {c["patient"]: {r["rule"]: r["decision"] for r in c["trace"]}  # reference-arm rule outputs (v2.1)
           for c in map(json.loads, open("drive_sync/cases/cases_v3.jsonl")) if c["source"] == "expert"}
    pipe = {r["patient"]: r for r in map(json.loads, open("drive_sync/cases/pipeline.jsonl"))}  # AI arm, full records
    ai = {p: {t["rule"]: t["decision"] for t in r["case"]["trace"]} for p, r in pipe.items()}  # AI-arm rule outputs
    ev = pd.read_csv("docs/eval_qc.csv").set_index("patient")  # targets and trigger flags
    assert len(disc) == 100 and len(exp) == 100 and len(ai) == 100 and len(ev) == 100, "expected 100 patients (E19)"
    return {"disc": disc, "les": les, "exp": exp, "ai": ai, "pipe": pipe, "ev": ev}


# ------------------------------------------------------------------ segmentation ------------------------------------------------------------------
def segmentation(D):
    """Voxel-, lesion- and patient-level agreement of harmonised AI outlines with expert outlines.

    Args:
        D: output of load().
    Returns:
        dict per tracer: Dice (median, bootstrap CI), detection sensitivity overall and by expert lesion volume
        (pooled, patient-cluster bootstrap CI), AI regions without expert match (pooled, cluster CI),
        Spearman rho of total tumour volume (bootstrap CI), Bland-Altman of total tumour volume (log scale)
        and of patient SUVmax (log scale).
    """
    disc, les = D["disc"], D["les"]  # shorthand
    pts = np.array(disc.index)  # patient order used for cluster resampling
    out = {}
    for tr in ["PSMA", "FDG"]:
        r = {}
        for src in ["raw", "harm"]:  # Dice per scan, raw model output and harmonised outlines
            x = disc[f"dice_{src}_{tr}"].to_numpy()  # one Dice per patient for this tracer
            r[f"dice_{src}_median"] = boot(lambda i, x=x: np.median(x[i]), len(x))  # median with bootstrap CI
            r[f"dice_{src}_mean"] = round(float(x.mean()), 4)  # mean (reported alongside the median)
        e = les[(les.source == "expert_vs_harm") & (les.tracer == tr)]  # expert lesions, matched or missed by harm AI
        a = les[(les.source == "harm") & (les.tracer == tr)]  # AI lesions, matched or extra
        ge = {p: g for p, g in e.groupby("patient")}  # expert lesions per patient (cluster unit)
        ga = {p: g for p, g in a.groupby("patient")}  # AI lesions per patient

        def pooled(groups, sel, hit):
            """Pooled proportion over resampled patients: sum(hit) / count, lesions restricted by sel."""
            def f(i):
                parts = [groups[p] for p in pts[i] if p in groups]  # lesions of the drawn patients (repeats kept)
                if not parts:  # no lesions drawn
                    return float("nan")
                g = pd.concat(parts)  # pooled lesion table for this resample
                g = g[sel(g)]  # volume stratum
                return float(hit(g).mean()) if len(g) else float("nan")  # pooled proportion
            return f

        det = lambda g: g.status == "matched"  # an expert lesion is detected if any AI voxel overlaps it
        for name, sel in [("all", lambda g: g.vol_ml >= 0), ("lt_0.5ml", lambda g: g.vol_ml < 0.5),
                          ("0.5_1ml", lambda g: (g.vol_ml >= 0.5) & (g.vol_ml < 1)), ("ge_1ml", lambda g: g.vol_ml >= 1)]:
            sub = e[sel(e)]  # lesions in this stratum (whole cohort)
            r[f"detection_{name}"] = {**boot(pooled(ge, sel, det), len(pts)),
                                      "k": int(det(sub).sum()), "n": int(len(sub))}  # counts plus cluster CI
        unm = lambda g: g.status == "extra"  # an AI component with no overlap with any expert lesion
        r["unmatched_ai"] = {**boot(pooled(ga, lambda g: g.vol_ml >= 0, unm), len(pts)),
                             "k": int(unm(a).sum()), "n": int(len(a))}
        # false positives per patient: model regions with no expert overlap (count, volume in mL), zero if none;
        # harmonised outlines keep the original keys, raw model output gets the prefix "raw_"
        for src, pre in (("harm", ""), ("raw", "raw_")):
            gs = {p: g for p, g in les[(les.source == src) & (les.tracer == tr)].groupby("patient")}  # model lesions
            fp_n = np.array([int(unm(gs[p]).sum()) if p in gs else 0 for p in pts])  # false-positive lesions per patient
            fp_ml = np.array([float(gs[p].vol_ml[unm(gs[p])].sum()) if p in gs else 0.0 for p in pts])  # their volume (mL)
            ai_ml = np.array([float(gs[p].vol_ml.sum()) if p in gs else 0.0 for p in pts])  # all model volume (mL)
            n_all = int(sum(len(g) for g in gs.values()))  # model lesions, pooled
            r[f"{pre}fp_lesion_share"] = {**boot(pooled(gs, lambda g: g.vol_ml >= 0, unm), len(pts)),
                                          "k": int(fp_n.sum()), "n": n_all}  # pooled share of model lesions
            r[f"{pre}fp_patients"] = wilson(int((fp_n > 0).sum()), len(pts))  # patients with >= 1 false positive
            r[f"{pre}fp_lesions_per_patient"] = {"median": float(np.median(fp_n)), "q1": float(np.percentile(fp_n, 25)),
                                                 "q3": float(np.percentile(fp_n, 75)), "max": int(fp_n.max()),
                                                 "mean": boot(lambda i, x=fp_n: x[i].mean(), len(pts))}
            r[f"{pre}fp_volume_ml"] = {"median": round(float(np.median(fp_ml)), 2),
                                       "q1": round(float(np.percentile(fp_ml, 25)), 2),
                                       "q3": round(float(np.percentile(fp_ml, 75)), 2), "max": round(float(fp_ml.max()), 1),
                                       "mean": boot(lambda i, x=fp_ml: x[i].mean(), len(pts))}  # mL per patient
            r[f"{pre}fp_volume_fraction"] = boot(lambda i, x=fp_ml, y=ai_ml: x[i].sum() / max(y[i].sum(), 1e-9), len(pts))
        ex, ah = disc[f"expert_{tr.lower()}_ttb_ml"].to_numpy(), disc[f"harm_{tr.lower()}_ttb_ml"].to_numpy()  # mL
        r["ttb_spearman"] = boot(lambda i: sps.spearmanr(ex[i], ah[i])[0], len(ex))  # rank correlation, total volume
        r["ttb_bland_altman"] = bland_altman(ah, ex, log_scale=True)  # skewed volumes: ratio scale
        smx_e = e.groupby("patient").suvmax.max()  # expert SUVmax per patient (g/mL), from lesion table
        smx_a = a.groupby("patient").suvmax.max()  # AI SUVmax per patient (g/mL)
        both = smx_e.index.intersection(smx_a.index)  # patients with lesions on both sides
        r["suvmax_identical"] = wilson(int((np.abs(smx_e[both] - smx_a[both]) < 0.01).sum()), len(both))  # same hottest voxel
        r["suvmax_bland_altman"] = bland_altman(smx_a[both], smx_e[both], log_scale=True)  # ratio scale
        r["suvmax_nonparam_loa"] = nonparam_loa(smx_a[both], smx_e[both], ratio=True)  # non-parametric ratio LoA
        r["suvmax_n_patients"] = int(len(both))  # patients contributing
        out[tr] = r
        log.info("segmentation %s: Dice %s, detection %s", tr, r["dice_harm_median"], r["detection_all"])
    # FDG+/PSMA- volume (10 mm margin): zeros are frequent, so non-parametric percentile LoA are reported alongside parametric
    for src in ["raw", "harm"]:
        e10, m10 = disc.expert_discordant_ml_m10.to_numpy(), disc[f"{src}_discordant_ml_m10"].to_numpy()  # mL
        out[f"fdgpos_psmaneg_{src}"] = {
            "bland_altman": bland_altman(m10, e10, log_scale=False),  # parametric mean difference and LoA in mL
            "nonparam_loa": nonparam_loa(m10, e10, ratio=False),  # non-parametric 2.5th-97.5th percentile LoA in mL
            "median_difference": boot(lambda i: np.median(m10[i] - e10[i]), len(e10)),  # robust bias, mL
            "spearman": boot(lambda i: sps.spearmanr(e10[i], m10[i])[0], len(e10)),  # rank agreement
            "n_zero_expert": int((e10 == 0).sum()), "n_zero_ai": int((m10 == 0).sum())}  # why a log scale is not used
    return out


# ------------------------------------------------------------------ rule outputs ------------------------------------------------------------------
def rule_outputs(D):
    """Agreement of rule outputs (v2.1) on AI outlines with those on expert outlines.

    Args:
        D: output of load().
    Returns:
        dict per rule (agreement with Wilson CI, kappa on determinate outputs with bootstrap CI, discordance by
        direction, indeterminate count) plus patient-level and output-level totals and near/far strata.
    """
    exp, ai = D["exp"], D["ai"]  # rule outputs per patient
    pts = sorted(exp)  # fixed patient order
    out = {}
    for r in RULES:
        e = np.array([exp[p][r] for p in pts]); a = np.array([ai[p][r] for p in pts])  # outputs as arrays
        det = a != "indeterminate"  # kappa is computed on determinate AI outputs only
        eb, ab = (e[det] == "eligible").astype(float), (a[det] == "eligible").astype(float)  # 1 = eligible
        out[r] = {"agreement": wilson(int((e == a).sum()), len(pts)),  # identical output, indeterminate counts as different
                  "kappa": boot(lambda i: kappa(eb[i], ab[i]), len(eb)), "n_kappa": int(det.sum()),
                  "kappa_3cat": boot(lambda i, e=e, a=a: kappa(e[i], a[i]), len(pts)),  # 3-category kappa (incl. indeterminate)
                  "positive_only_on_ai": int(((e == "ineligible") & (a == "eligible")).sum()),  # eligible only on AI outlines
                  "negative_only_on_ai": int(((e == "eligible") & (a == "ineligible")).sum()),  # ineligible only on AI outlines
                  "indeterminate": int((~det).sum()), "reference_eligible": int((e == "eligible").sum())}
    disc_out = [(p, r) for p in pts for r in RULES if ai[p][r] != "indeterminate" and ai[p][r] != exp[p][r]]  # discordant outputs
    nonagree_pts = {p for p in pts for r in RULES if ai[p][r] != exp[p][r]}  # discordant or indeterminate
    n_neg = sum(exp[p][r] == "eligible" for p, r in disc_out)  # ineligible only on AI outlines
    out["any_discordant_patients"] = wilson(len({p for p, _ in disc_out}), len(pts))  # patients with >= 1 discordant binary output
    out["any_nonagree_patients"] = wilson(len(nonagree_pts), len(pts))  # patients with any non-agreement (incl. indeterminate)
    out["discordant_outputs"] = len(disc_out)  # total discordant outputs (3 rules x 100 patients)
    out["negative_share"] = wilson(n_neg, len(disc_out))  # share of discordant outputs that are ineligible only on AI
    out["indeterminate_patients"] = len({p for p in pts for r in RULES if ai[p][r] == "indeterminate"})  # patients
    # near / far strata evaluated on rules v2.1 (stratum labels from expert outlines, boundaries post hoc in decision_margin.py)
    m = pd.read_csv("docs/decision_margin.csv")  # one row per patient and rule
    strata = {}
    for r in RULES:
        g = m[m.rule == r].set_index("patient")  # this rule's near/far labels
        rr = {}
        for st in ["near", "far"]:
            sp = [p for p in pts if g.loc[p, "stratum"] == st]  # patients in this stratum
            es = np.array([exp[p][r] for p in sp]); as_ = np.array([ai[p][r] for p in sp])  # v2.1 outputs
            det = as_ != "indeterminate"  # determinate AI outputs for binary kappa
            eb, ab = (es[det] == "eligible").astype(float), (as_[det] == "eligible").astype(float)
            rr[st] = {"agreement": wilson(int((es == as_).sum()), len(sp)),
                      "kappa": boot(lambda i, eb=eb, ab=ab: kappa(eb[i], ab[i]), len(eb)),
                      "kappa_3cat": boot(lambda i, es=es, as_=as_: kappa(es[i], as_[i]), len(sp))}
        near_p = [p for p in pts if g.loc[p, "stratum"] == "near"]
        far_p = [p for p in pts if g.loc[p, "stratum"] == "far"]
        n_dis = sum(exp[p][r] != ai[p][r] for p in near_p)  # non-agreement (discordant or indeterminate)
        f_dis = sum(exp[p][r] != ai[p][r] for p in far_p)
        tab = [[n_dis, len(near_p) - n_dis], [f_dis, len(far_p) - f_dis]]  # 2x2 table
        rr["fisher_p_two_sided"] = round(float(sps.fisher_exact(tab)[1]), 4)  # exploratory comparison of strata
        strata[r] = rr
    out["margin_strata"] = strata
    log.info("rule outputs: %s patients with a discordant output", out["any_discordant_patients"])
    return out


# ------------------------------------------------------------------ review triggers ------------------------------------------------------------------
def triggers(D):
    """Flag rate, sensitivity, specificity, PPV and enrichment of each review trigger against three targets.

    Args:
        D: output of load().
    Returns:
        dict trigger -> target -> metrics. Targets: needs_review (segmentation failure or discordant output),
        discordant (>= 1 discordant output), seg_failure (segmentation failure alone).
    """
    ev = D["ev"].copy()  # per-patient table (copy so we can add AI-side near-threshold columns)
    # AI-side near-threshold trigger: same near criteria applied strictly to AI-arm measurements (no expert outlines)
    ai_near_any, ai_near_fdg = [], []
    for p in ev.index:
        m = D["pipe"][p]["case"]["measurements"]
        pls = D["pipe"][p]["case"]["psma_lesions"]
        meas = sorted([l for l in pls if l.get("long_axis_mm", 0) >= 10.0], key=lambda x: -x.get("vol_ml", 0))
        targets = meas[:5]  # up to five largest measurable PSMA lesions
        liver = m.get("liver_suvmean", np.nan)
        fdg_disc = m.get("discordant_ml_m10", np.nan)
        n_fdg = (fdg_disc is not None) and (not np.isnan(fdg_disc)) and (abs(fdg_disc - 1.0) < 1.0)
        if len(meas) == 0 or liver is None or np.isnan(liver):
            n_vis = True  # indeterminate or no measurable lesion
        else:
            n_low = sum(l["suv_max"] <= liver for l in meas)
            n_vis = (0 < n_low <= 3) or (n_low == 0 and min(l["suv_max"] for l in meas) < 1.5 * liver)
        psma_max = m.get("psma_suvmax", np.nan)
        n_faint = sum(l["suv_max"] < 10.0 for l in targets)
        min_t = min((l["suv_max"] for l in targets), default=0.0)
        n_th = ((len(targets) == 0) or (n_faint == 1) or (n_faint == 0 and min_t < 12.5)
                or (psma_max is not None and not np.isnan(psma_max) and 15.0 <= psma_max <= 25.0) or n_fdg)
        ai_near_any.append(bool(n_fdg or n_vis or n_th))
        ai_near_fdg.append(bool(n_fdg))
    ev["AI_near_review"] = ai_near_any  # AI-side near-threshold trigger (any rule)
    ev["AI_near_fdg_review"] = ai_near_fdg  # AI-side near-threshold trigger (FDG screen)
    ev["V3_or_AI_near_review"] = ev.V3_review.astype(bool) | ev.AI_near_review.astype(bool)  # combined
    tgt = {"needs_review": ev.V1_needs_review.astype(bool),  # union of the two below (49 patients)
           "discordant": ev.wrong_decisions.fillna("") != "",  # >= 1 discordant rule output (34)
           "seg_failure": ev.seg_failures.fillna("") != ""}  # > 25% of expert volume missed, or no AI lesion (24)
    trig = {"QC rule": "V3", "M1 (images)": "M1", "M2 (+ measurements)": "M2", "M3 (+ QC findings)": "M3",
            "QC rule or M3": "V3+M3", "AI near-threshold (any)": "AI_near",
            "AI near-threshold (FDG)": "AI_near_fdg", "QC rule or AI-near": "V3_or_AI_near"}
    out = {"targets": {k: int(v.sum()) for k, v in tgt.items()}}
    for name, col in trig.items():
        f = ev[f"{col}_review"].astype(bool)  # patients sent to review by this trigger
        r = {"flag_rate": wilson(int(f.sum()), len(ev))}
        for k, t in tgt.items():
            tp, fp = int((f & t).sum()), int((f & ~t).sum())  # true / false positives
            pos, neg = int(t.sum()), int((~t).sum())  # target prevalence
            r[k] = {"sensitivity": wilson(tp, pos), "specificity": wilson(neg - fp, neg), "ppv": wilson(tp, tp + fp),
                    "expected_by_chance": round(int(f.sum()) * pos / len(ev), 1),  # random flagging of the same number
                    "p_hypergeom": float(f"{sps.hypergeom.sf(tp - 1, len(ev), pos, int(f.sum())):.3g}"),  # P(X >= tp)
                    "missed": pos - tp}  # target patients released without review
        out[name] = r
    log.info("triggers: %s", {k: out[k]["discordant"]["sensitivity"] for k in trig})
    return out


# ------------------------------------------------------------------ reports ------------------------------------------------------------------
def reports(D):
    """Error-free rate, errors per report by type, decision restatement and checker precision.

    Args:
        D: output of load().
    Returns:
        dict per run (full report, M1-M3 review texts) plus decision restatement and checker precision.
    """
    out = {}
    for tag, name in [("pipeline40", "Full report"), ("M1", "Review M1"), ("M2", "Review M2"), ("M3", "Review M3")]:
        q = pd.read_csv(f"docs/q2_{tag}.csv").fillna(0)  # one row per report
        n_err = q.n_errors.to_numpy(float)  # errors per report
        types = {t: int(q[t].sum()) if t in q else 0 for t in ["wrong_status", "wrong_site", "unsupported_number", "unknown_id"]}
        out[name] = {"error_free": wilson(int((n_err == 0).sum()), len(q)), "total_errors": int(n_err.sum()),
                     "errors_per_report": boot(lambda i: n_err[i].mean(), len(n_err)), "by_type": types}
    ok = []  # decision restated correctly, per rule and report
    for r in map(json.loads, open("drive_sync/cases/reports_pipeline_26b.jsonl")):  # full reports (prompt 4.0)
        ok += [d["decision_ok"] for d in check_decisions(r["report"], {"trace": D["pipe"][r["patient"]]["case"]["trace"]})]
    out["decisions_restated"] = wilson(sum(ok), len(ok))  # against the AI-arm trace the model was given
    out["checker_precision"] = wilson(*CHECKER_SAMPLE)  # manual check of a random sample of flagged errors
    return out


# ------------------------------------------------------------------ robustness (pass-through) ------------------------------------------------------------------
def robustness(D):
    """Collect robustness analyses, recomputing registration-margin and TheraP-target rows on unified rules v2.1.

    Args:
        D: output of load() (used for v2.1 registration-margin and TheraP-definition sensitivity).
    Returns:
        dict with registration-margin agreement (v2.1), FDG+/PSMA- volume agreement by margin,
        well-registered subsets, TheraP measurable-lesion definitions (v2.1), raw vs harmonised kappa,
        and oracle filter ablation.
    """
    exp_full = {c["patient"]: c for c in map(json.loads, open("drive_sync/cases/cases_v3.jsonl")) if c["source"] == "expert"}  # v2.1 expert cases
    pipe = D["pipe"]  # v2.1 AI cases
    pts = sorted(exp_full)  # fixed 100-patient order
    # Registration-margin agreement (5, 10, 15 mm) on unified rules v2.1
    margin_v21 = []
    for mm in [5, 10, 15]:
        key = f"discordant_ml_m{mm}"  # per-patient FDG+/PSMA- volume at this margin (mL)
        for rule in ["FDG_screen", "TheraP"]:
            e_vec, a_vec = [], []
            for p in pts:
                em, am = exp_full[p]["measurements"], pipe[p]["case"]["measurements"]
                if rule == "FDG_screen":
                    e_dec = "eligible" if em[key] < 1.0 else "ineligible"
                    a_dec = "indeterminate" if am["fdg_n_lesions"] == 0 else ("eligible" if am[key] < 1.0 else "ineligible")
                else:
                    el = [l for l in exp_full[p]["psma_lesions"] if l["therap_target"]]
                    al = [l for l in pipe[p]["case"]["psma_lesions"] if l["therap_target"]]
                    e_ok = bool(el) and em["psma_suvmax"] >= 20 and min(l["suv_max"] for l in el) >= 10 and em[key] < 1.0
                    a_psma = bool(al) and am["psma_suvmax"] >= 20 and min(l["suv_max"] for l in al) >= 10
                    e_dec = "eligible" if e_ok else "ineligible"
                    a_dec = "indeterminate" if (am["fdg_n_lesions"] == 0 and a_psma) else ("eligible" if (a_psma and am[key] < 1.0) else "ineligible")
                e_vec.append(e_dec); a_vec.append(a_dec)
            det = [i for i, a in enumerate(a_vec) if a != "indeterminate"]  # determinate AI outputs for binary kappa
            k_val = kappa([e_vec[i] for i in det], [a_vec[i] for i in det])
            margin_v21.append({"rule": rule, "margin_mm": mm, "agreement": round(sum(e == a for e, a in zip(e_vec, a_vec)) / len(pts), 4),
                               "kappa": round(float(k_val), 3),
                               "flips_to_ineligible": sum(e == "eligible" and a == "ineligible" for e, a in zip(e_vec, a_vec)),
                               "flips_to_eligible": sum(e == "ineligible" and a == "eligible" for e, a in zip(e_vec, a_vec))})
    # TheraP target-lesion definitions on unified rules v2.1 (matching Table 3's 30 expert-eligible and kappa 0.57)
    th_v21 = []
    for defn, sel in [
        ("all >=0.5 mL", lambda x: [l for l in x if l["vol_ml"] >= 0.5]),
        ("all >=10 mm", lambda x: [l for l in x if l["long_axis_mm"] >= 10.0]),
        ("<=5 targets >=10 mm (main)", lambda x: [l for l in x if l["therap_target"]]),
    ]:
        e_vec, a_vec = [], []
        for p in pts:
            em, am = exp_full[p]["measurements"], pipe[p]["case"]["measurements"]
            el, al = sel(exp_full[p]["psma_lesions"]), sel(pipe[p]["case"]["psma_lesions"])
            e_ok = bool(el) and em["psma_suvmax"] >= 20 and min(l["suv_max"] for l in el) >= 10 and em["discordant_ml_m10"] < 1.0
            a_psma = bool(al) and am["psma_suvmax"] >= 20 and min(l["suv_max"] for l in al) >= 10
            e_vec.append("eligible" if e_ok else "ineligible")
            a_vec.append("indeterminate" if (am["fdg_n_lesions"] == 0 and a_psma) else ("eligible" if (a_psma and am["discordant_ml_m10"] < 1.0) else "ineligible"))
        det = [i for i, a in enumerate(a_vec) if a != "indeterminate"]
        k_val = kappa([e_vec[i] for i in det], [a_vec[i] for i in det])
        th_v21.append({"definition": defn, "source": "harm",
                       "n_expert_eligible": sum(e == "eligible" for e in e_vec),
                       "n_model_eligible": sum(a == "eligible" for a in a_vec),
                       "agreement": round(sum(e == a for e, a in zip(e_vec, a_vec)) / len(pts), 4),
                       "kappa": round(float(k_val), 3)})
    dv = pd.read_csv("docs/discordant_volume_agreement.csv")  # FDG+/PSMA- volume agreement by margin
    rs = pd.read_csv("docs/registration_sensitivity.csv")  # subsets by registration quality
    ct = pd.read_csv("docs/ci_table.csv")  # raw vs harmonised kappa (binary v2.0, bootstrap seed 0)
    ct = ct[ct.metric.str.startswith("kappa_")]  # kappa rows only
    nx = pd.read_csv("docs/noextra_ablation.csv")  # oracle removal of AI regions without expert match
    nx = nx[(nx.margin_mm == 10) & (nx.cut_ml == 1.0) & nx.rule.isin(["VISION", "FDG_screen"])
            & nx.source.isin(["harm", "harm_nx"])]
    return {"margin_agreement": margin_v21,
            "margin_volume": dv[dv.source == "harm"].to_dict("records"),
            "registration_subsets": rs.to_dict("records"),
            "therap_definitions": th_v21,
            "raw_vs_harm_kappa": ct.to_dict("records"),
            "oracle_filter": nx[["rule", "source", "agreement", "kappa", "flips_to_ineligible", "flips_to_eligible"]].to_dict("records"),
            "sources": ["drive_sync/cases/cases_v3.jsonl", "drive_sync/cases/pipeline.jsonl",
                        "docs/discordant_volume_agreement.csv", "docs/registration_sensitivity.csv",
                        "docs/ci_table.csv", "docs/noextra_ablation.csv"]}


# ------------------------------------------------------------------ markdown ------------------------------------------------------------------
def pct(w):
    """Format a Wilson dict as 'k/n (p%, lo–hi%)'."""
    return "–" if w["p"] is None else f"{w['k']}/{w['n']} ({100 * w['p']:.0f}%, {100 * w['lo']:.0f}–{100 * w['hi']:.0f}%)"


def ci(b, nd=2):
    """Format a bootstrap dict as 'point (lo–hi)'."""
    return f"{b['point']:.{nd}f} ({b['lo']:.{nd}f}–{b['hi']:.{nd}f})"


def markdown(M):
    """Human-readable summary of the metrics.

    Args:
        M: the full metrics dict.
    Returns:
        Markdown string.
    """
    L = ["# Paper metrics (95% CIs)", "", "Generated by `scripts/evaluation/paper_metrics.py` (seed 42, 2000 bootstrap resamples). "
         "Wilson CIs for proportions; patient-level (cluster) percentile bootstrap for medians, rho, kappa and pooled lesion "
         "proportions; Bland-Altman CIs after Bland & Altman 1986.", "", "## Segmentation (harmonised outlines)", ""]
    S = M["segmentation"]
    for tr in ["PSMA", "FDG"]:
        s = S[tr]; ba = s["ttb_bland_altman"]; sb = s["suvmax_bland_altman"]
        L += [f"**{tr}**: Dice median {ci(s['dice_harm_median'])} (raw {ci(s['dice_raw_median'])}); detection "
              f"{s['detection_all']['k']}/{s['detection_all']['n']} = {ci(s['detection_all'])}; <0.5 mL {ci(s['detection_lt_0.5ml'])}; "
              f"0.5–1 mL {ci(s['detection_0.5_1ml'])}; ≥1 mL {ci(s['detection_ge_1ml'])}; AI regions without match "
              f"{s['unmatched_ai']['k']}/{s['unmatched_ai']['n']} = {ci(s['unmatched_ai'])}; TTB rho {ci(s['ttb_spearman'])}; "
              f"TTB Bland-Altman ratio {ba['bias']} ({ba['bias_ci'][0]}–{ba['bias_ci'][1]}), LoA {ba['loa_lo']}–{ba['loa_hi']} "
              f"(n {ba['n']}, excluded {ba['n_excluded']}); SUVmax identical {pct(s['suvmax_identical'])}; SUVmax ratio "
              f"{sb['bias']}, LoA {sb['loa_lo']}–{sb['loa_hi']}", ""]
    for src in ["raw", "harm"]:
        f = S[f"fdgpos_psmaneg_{src}"]; ba = f["bland_altman"]; np_loa = f["nonparam_loa"]
        L += [f"**FDG+/PSMA− ({src})**: median difference {ci(f['median_difference'])} mL, non-parametric LoA (2.5th–97.5th) "
              f"{ci(np_loa['p2_5'])} to {ci(np_loa['p97_5'])} mL; parametric mean {ba['bias']} mL ({ba['bias_ci'][0]}–{ba['bias_ci'][1]}), "
              f"LoA {ba['loa_lo']} to {ba['loa_hi']} mL; rho {ci(f['spearman'])}; zeros expert {f['n_zero_expert']}, AI {f['n_zero_ai']}", ""]
    R = M["rule_outputs"]
    L += ["## Rule outputs (rules v2.1)", "", "| rule | agreement | kappa binary (n) | kappa 3-cat | ineligible only on AI | eligible only on AI | indeterminate |", "|---|---|---|---|---|---|---|"]
    for r in RULES:
        x = R[r]
        L.append(f"| {r} | {pct(x['agreement'])} | {ci(x['kappa'])} ({x['n_kappa']}) | {ci(x['kappa_3cat'])} | {x['negative_only_on_ai']} | {x['positive_only_on_ai']} | {x['indeterminate']} |")
    L += ["", f"Patients with ≥ 1 discordant binary output: {pct(R['any_discordant_patients'])}; any non-agreement (incl. indeterminate): {pct(R['any_nonagree_patients'])}; "
          f"discordant binary outputs {R['discordant_outputs']}, ineligible only on AI {pct(R['negative_share'])}; patients with an indeterminate output {R['indeterminate_patients']}.", "",
          "| rule | near: agreement | near: kappa | far: agreement | far: kappa | Fisher P (v2.1) |", "|---|---|---|---|---|---|"]
    for r in RULES:
        x = R["margin_strata"][r]
        L.append(f"| {r} | {pct(x['near']['agreement'])} | {ci(x['near']['kappa'])} | {pct(x['far']['agreement'])} | {ci(x['far']['kappa'])} | {x['fisher_p_two_sided']} |")
    T = M["triggers"]
    L += ["", f"## Review triggers (targets: {T['targets']})", "",
          "| trigger | flagged | target | sensitivity | specificity | PPV | expected | P |", "|---|---|---|---|---|---|---|---|"]
    for k, v in T.items():
        if k == "targets":
            continue
        for t in ["needs_review", "discordant", "seg_failure"]:
            x = v[t]
            L.append(f"| {k} | {pct(v['flag_rate'])} | {t} | {pct(x['sensitivity'])} | {pct(x['specificity'])} | {pct(x['ppv'])} | {x['expected_by_chance']} | {x['p_hypergeom']} |")
    P = M["reports"]
    L += ["", "## Reports", "", "| run | error-free | errors | errors per report | by type |", "|---|---|---|---|---|"]
    for k in ["Full report", "Review M1", "Review M2", "Review M3"]:
        x = P[k]
        L.append(f"| {k} | {pct(x['error_free'])} | {x['total_errors']} | {ci(x['errors_per_report'])} | {x['by_type']} |")
    L += ["", f"Decisions restated correctly (full reports): {pct(P['decisions_restated'])}. Checker precision: {pct(P['checker_precision'])}.", "",
          "## Robustness (pass-through)", "", "```", json.dumps(M["robustness"], indent=1, default=str), "```", ""]
    return "\n".join(L)


def main():
    """Compute all metrics and write docs/paper_metrics.json and docs/paper_metrics.md.

    Returns:
        The metrics dict.
    """
    D = load()  # read inputs once
    M = {"segmentation": segmentation(D), "rule_outputs": rule_outputs(D), "triggers": triggers(D),
         "reports": reports(D), "robustness": robustness(D), "seed": SEED, "n_boot": N_BOOT}
    json.dump(M, open("docs/paper_metrics.json", "w"), indent=1, default=float)  # machine-readable
    open("docs/paper_metrics.md", "w").write(markdown(M))  # human-readable
    log.info("wrote docs/paper_metrics.json and docs/paper_metrics.md")
    return M


if __name__ == "__main__":
    main()
