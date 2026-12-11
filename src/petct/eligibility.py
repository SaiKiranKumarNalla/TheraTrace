"""LuPSMA eligibility rules engine with a criterion-by-criterion trace.

Deterministic, versioned code decides eligibility; the LLM reporter only verbalises the trace (never decides).
Each rule returns {"rule", "decision", "criteria": [{"criterion", "value", "threshold", "pass"}...]} so a report's
stated decision, quoted values and cited reason can be checked against it (TheraTrace-Check reason check).

Rules (simplified from trial criteria; approximations stated in docs/RESULTS_discordance.md):
- TheraP (Hofman, Lancet 2021): PSMA SUVmax >= 20 at a site; SUVmax >= 10 at measurable sites; no FDG+/PSMA- disease.
  Default (rules 2.0, "recist"): measurable sites = up to 5 target lesions with in-plane long axis >= 10 mm (largest
  first, RECIST-like). Legacy (rules 1.0, "all_measurable"): every lesion >= 0.5 mL; it saturates in high-burden disease
  (77/100 DEEP-PSMA patients ineligible regardless of segmentation, docs/decision_margin.md) and is kept only to
  reproduce earlier tables.
- VISION (Sartor, NEJM 2021), PET-only approximation: >= 1 measurable PSMA lesion; none with SUVmax <= liver SUVmean
  (CT size criteria for PSMA-negative lesions are not reproduced).
- FDG screen (Peter Mac / Buteau): no FDG+/PSMA- disease.
"""
from __future__ import annotations

RULES_VERSION = "2.1"  # 2.1: empty FDG segmentation -> FDG criterion not assessable; 2.0: RECIST-like TheraP targets
# Decisions: "eligible" (all criteria met), "ineligible" (a criterion fails), "indeterminate" (no criterion fails but one
# cannot be assessed -> human review). Absence of detections is not evidence of absence (train_0098: the model found no
# FDG disease, the expert 168 mL; rules 2.0 passed the FDG criterion and called the patient eligible).
TARGET_MIN_AXIS_MM = 10.0  # RECIST measurable long axis
MAX_TARGETS = 5  # RECIST maximum number of target lesions


def _crit(name: str, value: float, threshold: float, ok: bool | None) -> dict:
    """One criterion row of the trace (value and threshold in the criterion's own units); ok None = not assessable."""
    return {"criterion": name, "value": round(float(value), 2), "threshold": threshold, "pass": None if ok is None else bool(ok)}


def therap_targets(lesions) -> tuple[int, float]:
    """RECIST-like TheraP target lesions from (suvmax, long_axis_mm) pairs.

    Args:
        lesions: iterable of (SUVmax in SUVbw, in-plane long axis in mm), one per PSMA lesion.
    Returns:
        (n_targets, lowest target SUVmax): targets are the up-to-5 lesions with long axis >= 10 mm, largest axis first;
        (0, nan) when no lesion qualifies.
    """
    tg = sorted([l for l in lesions if l[1] >= TARGET_MIN_AXIS_MM], key=lambda l: -l[1])[:MAX_TARGETS]
    return len(tg), (min(l[0] for l in tg) if tg else float("nan"))


def evaluate(m: dict, disc_ml_cut: float = 1.0, margin_mm: int = 10, therap: str = "recist") -> list[dict]:
    """Apply all rules to one patient's measurements.

    Args:
        m: measurements with keys psma_suvmax, min_lesion_suvmax, n_measurable, n_lesions_below_liver,
           liver_suvmean, discordant_ml_m{5,10,15} (mL, FDG+/PSMA- volume at that registration margin); optional
           fdg_n_lesions (rules 2.1: 0 -> the FDG criterion is not assessable; absent -> 2.0 behaviour).
        disc_ml_cut: discordant volume (mL) at or above which discordance is declared.
        margin_mm: which registration-tolerance margin to use (5, 10 or 15).
        therap: "recist" (default; needs m["n_targets"], m["target_min_suvmax"] from therap_targets) or
            "all_measurable" (legacy rules 1.0; uses m["min_lesion_suvmax"]).
    Returns:
        list of rule traces.
    """
    disc = m[f"discordant_ml_m{margin_mm}"]
    fdg_empty = m.get("fdg_n_lesions") == 0  # no FDG lesion segmented at all: cannot tell "no disease" from "missed"
    c_disc = _crit(f"FDG+/PSMA- disease < {disc_ml_cut} mL", disc, disc_ml_cut, None if fdg_empty else disc < disc_ml_cut)
    if fdg_empty:
        c_disc["note"] = "not assessable: FDG segmentation is empty"
    if therap == "recist":
        tmin = m["target_min_suvmax"]
        c10 = _crit("target lesions (<= 5, long axis >= 10 mm) SUVmax >= 10", tmin if tmin == tmin else 0.0, 10,
                    m["n_targets"] > 0 and tmin >= 10)  # no target lesion -> not met (value reported as 0)
        version = RULES_VERSION
    elif therap == "all_measurable":
        c10 = _crit("all measurable lesions SUVmax >= 10", m["min_lesion_suvmax"], 10,
                    m["n_measurable"] > 0 and m["min_lesion_suvmax"] >= 10)
        version = "1.0"
    else:
        raise ValueError(f"unknown TheraP variant {therap!r}")
    therap_c = [_crit("PSMA SUVmax >= 20", m["psma_suvmax"], 20, m["psma_suvmax"] >= 20), c10, c_disc]
    vision = [_crit(">= 1 measurable PSMA lesion", m["n_measurable"], 1, m["n_measurable"] >= 1),
              _crit("no measurable lesion with SUVmax <= liver SUVmean", m["n_lesions_below_liver"], 0,
                    m["n_lesions_below_liver"] == 0)]
    out = []
    for name, crits in [("TheraP", therap_c), ("VISION", vision), ("FDG_screen", [c_disc])]:
        if any(c["pass"] is False for c in crits):
            dec = "ineligible"  # a failing criterion decides even if another cannot be assessed
        elif any(c["pass"] is None for c in crits):
            dec = "indeterminate"  # nothing fails, but something could not be checked -> human review
        else:
            dec = "eligible"
        out.append({"rule": name, "version": version, "decision": dec, "criteria": crits})
    return out
