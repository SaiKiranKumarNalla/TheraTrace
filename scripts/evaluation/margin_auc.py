"""Decision margin as a continuous review score: ROC AUC for predicting discordant criterion results.

Purpose: the near-threshold trigger in paper_metrics.py is binary (near / far). Here the same idea is made continuous:
for each patient, how far does each decisive value on the MODEL outlines lie from its criterion cut-off? A small
distance should predict that the expert outlines give a different criterion result. Only model-side values are used,
so the score is available at run time without expert outlines. The AUC is exploratory (same 100 patients).

Distances (unitless, relative to the cut-off; smaller = closer to flipping):
  FDG screen : |FDG+/PSMA- volume - 1 mL| / 1 mL                                      (10 mm margin, as in the paper)
  VISION     : |SUVmax of the faintest measurable lesion / liver SUVmean - 1|
               (met -> how far the faintest lesion is above liver; not met -> how far the lowest lesion is below it)
  TheraP     : min( |PSMA SUVmax / 20 - 1|, |faintest target SUVmax / 10 - 1|, |FDG+/PSMA- volume - 1| )
  any        : min of the three above
A missing value (no measurable lesion, no target, no liver, no FDG volume) gives distance 0: the result cannot be
trusted, so the patient is ranked first for review.

Targets (rules v2.1, the paper's main analysis):
  per criterion : criterion result on model outlines differs from expert outlines; patients with an indeterminate
                  model result are excluded for that criterion (they are flagged anyway).
  any           : >= 1 discordant criterion result (the paper's discordance target, 34 patients).

Inputs (derived only; AGENTS.md rule 6): drive_sync/cases/pipeline.jsonl, drive_sync/cases/cases_v3.jsonl,
docs/eval_qc.csv. Outputs: docs/margin_auc.json, docs/margin_auc.md.
Usage: .venv/bin/python scripts/evaluation/margin_auc.py
"""
from __future__ import annotations

import json  # JSONL inputs, JSON output
import math  # isnan / isfinite on plain floats
import sys  # sys.path for the src/ package

import numpy as np  # arrays and bootstrap
import pandas as pd  # per-patient targets table

sys.path.insert(0, "src")  # make the petct package importable when run from the repo root
from petct.runlog import get_logger  # noqa: E402  project logger (AGENTS.md rule 3)

log = get_logger(__name__, "margin_auc")  # logs/margin_auc.log plus console
SEED = 42  # bootstrap seed (AGENTS.md rule 7)
N_BOOT = 2000  # patient-level bootstrap resamples, as in paper_metrics.py
RULES = ["TheraP", "VISION", "FDG_screen"]  # rule identifiers as stored in the traces
FDG_CUT_ML = 1.0  # FDG+/PSMA- volume cut-off (mL), TheraP and FDG screen
THERAP_MAX = 20.0  # TheraP PSMA SUVmax cut-off (g/mL)
THERAP_TARGET = 10.0  # TheraP per-target SUVmax cut-off (g/mL)
MEASURABLE_MM = 10.0  # long axis (mm) for a measurable lesion
N_TARGETS = 5  # TheraP: up to five largest measurable lesions are targets


def _ok(x) -> bool:
    """Return True if x is a finite number (None and NaN count as missing).

    Args:
        x: any value from a measurement record.
    Returns:
        bool.
    """
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)  # None / NaN / inf are missing


def distances(meas: dict, psma_lesions: list[dict]) -> dict[str, float]:
    """Relative distance of each decisive model-side value from its cut-off (0 = on the cut-off or missing).

    Args:
        meas: case["measurements"] of one patient (SUV in g/mL, volumes in mL).
        psma_lesions: case["psma_lesions"] (suv_max g/mL, vol_ml mL, long_axis_mm mm).
    Returns:
        dict with keys TheraP, VISION, FDG_screen, any; unitless distances >= 0.
    """
    fdg = meas.get("discordant_ml_m10")  # FDG+/PSMA- volume with the paper's 10 mm margin (mL)
    d_fdg = abs(fdg - FDG_CUT_ML) / FDG_CUT_ML if _ok(fdg) else 0.0  # missing FDG volume -> cannot be trusted
    measurable = [l for l in psma_lesions if l.get("long_axis_mm", 0) >= MEASURABLE_MM]  # VISION/TheraP measurable set
    liver = meas.get("liver_suvmean")  # liver SUVmean (g/mL), VISION reference
    if measurable and _ok(liver) and liver > 0:
        d_vis = abs(min(l["suv_max"] for l in measurable) / liver - 1.0)  # faintest lesion vs liver, both directions
    else:
        d_vis = 0.0  # no measurable lesion or no liver: result indeterminate or fragile
    targets = sorted(measurable, key=lambda l: -l.get("vol_ml", 0))[:N_TARGETS]  # largest measurable lesions
    psma_max = meas.get("psma_suvmax")  # hottest PSMA lesion (g/mL)
    d_max = abs(psma_max / THERAP_MAX - 1.0) if _ok(psma_max) else 0.0  # distance from SUVmax 20
    d_tgt = abs(min(l["suv_max"] for l in targets) / THERAP_TARGET - 1.0) if targets else 0.0  # faintest target vs 10
    d_ther = min(d_max, d_tgt, d_fdg)  # the criterion closest to flipping decides TheraP's fragility
    return {"TheraP": d_ther, "VISION": d_vis, "FDG_screen": d_fdg, "any": min(d_ther, d_vis, d_fdg)}


def auc(score: np.ndarray, target: np.ndarray) -> float:
    """ROC AUC via the Mann-Whitney statistic (ties count one half).

    Args:
        score: higher = more likely positive (here: minus the distance).
        target: boolean array, True = discordant.
    Returns:
        AUC in [0, 1], or NaN if one class is empty.
    """
    pos, neg = score[target], score[~target]  # scores of discordant / concordant patients
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")  # AUC undefined without both classes
    diff = pos[:, None] - neg[None, :]  # every positive-negative pair
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.size)  # P(score_pos > score_neg)


def boot_auc(score: np.ndarray, target: np.ndarray, seed: int = SEED, n: int = N_BOOT) -> dict:
    """AUC with a patient-level percentile bootstrap 95% CI.

    Args:
        score, target: as in auc(); one entry per patient.
        seed: RNG seed (default 42).
        n: number of resamples.
    Returns:
        dict est, lo, hi (rounded to 3 decimals), n_pos, n.
    """
    rng = np.random.default_rng(seed)  # explicit seed (AGENTS.md rule 7)
    est = auc(score, target)
    reps = [auc(score[i], target[i]) for i in (rng.integers(0, len(score), len(score)) for _ in range(n))]
    reps = np.array([r for r in reps if not math.isnan(r)])  # drop resamples with one class only
    return {"est": round(est, 3), "lo": round(float(np.percentile(reps, 2.5)), 3),
            "hi": round(float(np.percentile(reps, 97.5)), 3), "n_pos": int(target.sum()), "n": int(len(target))}


def operating_point(dist: np.ndarray, target: np.ndarray, min_sens: float = 0.85) -> dict:
    """Largest distance cut-off whose sensitivity is at least min_sens, with the resulting flag rate.

    Args:
        dist: distances (flag when dist <= cut-off).
        target: boolean discordance.
        min_sens: required sensitivity (0.85 matches the binary near-threshold trigger).
    Returns:
        dict cutoff, sensitivity, specificity, flagged (count), n.
    """
    for c in np.sort(np.unique(dist)):  # smallest cut-off first -> fewest flags
        f = dist <= c
        sens = (f & target).sum() / target.sum()
        if sens >= min_sens:
            spec = (~f & ~target).sum() / (~target).sum()
            return {"cutoff": round(float(c), 3), "sensitivity": round(float(sens), 3),
                    "specificity": round(float(spec), 3), "flagged": int(f.sum()), "n": int(len(dist))}
    return {}


def main() -> None:
    """Compute per-criterion and any-criterion AUCs and write docs/margin_auc.{json,md}."""
    pipe = {r["patient"]: r["case"] for r in map(json.loads, open("drive_sync/cases/pipeline.jsonl"))}  # model arm
    exp = {c["patient"]: {t["rule"]: t["decision"] for t in c["trace"]}  # expert arm (v2.1)
           for c in map(json.loads, open("drive_sync/cases/cases_v3.jsonl")) if c["source"] == "expert"}
    ev = pd.read_csv("docs/eval_qc.csv").set_index("patient")  # paper's discordance target per patient
    pts = sorted(pipe)
    assert len(pts) == 100 and set(pts) == set(exp) == set(ev.index), "expected the same 100 patients (E19)"
    ai = {p: {t["rule"]: t["decision"] for t in pipe[p]["trace"]} for p in pts}  # model-arm results (v2.1)
    D = {p: distances(pipe[p]["measurements"], pipe[p]["psma_lesions"]) for p in pts}
    out = {}
    for r in RULES:
        keep = [p for p in pts if ai[p][r] != "indeterminate"]  # indeterminate model results are flagged anyway
        d = np.array([D[p][r] for p in keep]); t = np.array([ai[p][r] != exp[p][r] for p in keep])
        out[r] = {**boot_auc(-d, t), "operating_point": operating_point(d, t)}
    d = np.array([D[p]["any"] for p in pts]); t = (ev.loc[pts, "wrong_decisions"].fillna("") != "").to_numpy()
    out["any"] = {**boot_auc(-d, t), "operating_point": operating_point(d, t)}
    assert out["any"]["n_pos"] == 34, "discordance target should match the paper (34 patients)"
    json.dump(out, open("docs/margin_auc.json", "w"), indent=2)
    L = ["# Decision margin on model outlines as a review score (exploratory)", "",
         "Generated by `scripts/evaluation/margin_auc.py`. AUC = probability that a patient with a discordant result "
         "lies closer to a cut-off than one without; bootstrap 95% CI (2,000 patient resamples, seed 42).", "",
         "| criterion | n (discordant) | AUC (95% CI) | cut-off for ≥ 85% sensitivity | sensitivity | specificity | flagged |",
         "|---|---|---|---|---|---|---|"]
    for k, v in out.items():
        o = v["operating_point"]
        L.append(f"| {k} | {v['n']} ({v['n_pos']}) | {v['est']:.2f} ({v['lo']:.2f}–{v['hi']:.2f}) | {o.get('cutoff')} | "
                 f"{o.get('sensitivity')} | {o.get('specificity')} | {o.get('flagged')} |")
    open("docs/margin_auc.md", "w").write("\n".join(L) + "\n")
    log.info("margin AUC: %s", {k: (v["est"], v["lo"], v["hi"]) for k, v in out.items()})


if __name__ == "__main__":
    main()
