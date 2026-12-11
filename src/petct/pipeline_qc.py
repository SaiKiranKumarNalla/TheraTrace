"""Expert-free quality control of the automated pipeline: should this result be trusted or sent for human review?

The chain runs without any expert input: model segmentation -> harmonisation -> QC flags (this module) -> rules ->
MedGemma report. Expert outlines are used only afterwards, to score whether the flags caught the failures
(scripts/evaluation/eval_qc.py). Every input here is available on a new patient: the model's own lesions, the organ segmentation,
the PET, the scan's liver-based SUV cut-off and the registration quality.

Flags per tracer (thresholds fixed a priori on 2026-12-08, before any comparison with the expert; not tuned):
  no_lesions         the model segmented nothing for this tracer (cannot tell "no disease" from "missed").
  unexplained_uptake uptake above the scan's cut-off, outside normal organs and outside the model outline,
                     >= UNEXPLAINED_MIN_ML and >= UNEXPLAINED_FRAC of the model's volume (scripts/pipeline/unexplained_pass.py).
  physiological_site model lesions in organs with physiological uptake (possible false positives) -> 'check', not 'flag'.
  low_registration   PSMA<->FDG organ Dice below the cohort 25th percentile (affects FDG+/PSMA- volume) -> 'check'.
Pipeline status: REVIEW if any tracer is flagged or any rule is indeterminate; otherwise AUTO (with 'check' notes).

QC 1.1 (2026-12-08, E29): unexplained uptake counts only components at sites where metastatic prostate cancer occurs and
physiological uptake does not (DISEASE_SITE: bone except skull, prostate, soft tissue / unlabelled = nodes). In QC 1.0,
95% (PSMA) and 88% (FDG) of the unexplained volume was normal anatomy (salivary/lacrimal glands labelled 'skull',
liver above the FDG cut-off, blood pool, renal and bowel spill-over). The site list is standard anatomy, but it was
chosen after seeing the expert overlap, so QC 1.1 is a revised (not a priori) definition; QC 1.0 is kept for comparison.
"""
from __future__ import annotations

from petct.config import cfg_get  # thresholds live in configs/pipeline.yaml (qc block)
from petct.runlog import get_logger

log = get_logger(__name__)

QC_VERSION = "1.1"
UNEXPLAINED_MIN_ML = float(cfg_get("qc.unexplained_min_ml"))  # mL (default 5.0); below this, unexplained uptake is too small to change a rule
UNEXPLAINED_FRAC = float(cfg_get("qc.unexplained_frac"))  # default 0.25: unexplained volume as a share of the model's volume for this tracer
PHYSIO = {"PSMA": ("kidney", "urinary_bladder", "small_bowel", "duodenum", "colon", "stomach", "spleen", "gallbladder"),
          "FDG": ("brain", "heart", "kidney", "urinary_bladder", "small_bowel", "duodenum", "colon", "stomach")}
# bone labels that count as disease sites (skull excluded: salivary/lacrimal/brain uptake gets assigned to it)
DISEASE_BONE = ("vertebrae", "rib", "sternum", "clavicula", "scapula", "humerus", "femur", "hip", "sacrum", "costal")
DISEASE_SOFT = ("prostate", "soft_tissue", "")  # prostate bed; soft tissue / no organ label = nodal or soft-tissue disease


def disease_site(organ: str | None) -> bool:
    """True if an unexplained-uptake component lies where prostate-cancer metastases occur and normal uptake does not.

    Args:
        organ: TotalSegmentator organ name of the component (None or '' when outside every labelled organ).
    Returns:
        True for bone other than skull, prostate, soft tissue or unlabelled regions; False for organs with
        physiological uptake or blood pool (glands, liver, aorta, kidney, bowel, lung, muscle, ...).
    """
    o = organ if isinstance(organ, str) else ""  # pandas gives NaN for empty organ cells
    return o.startswith(DISEASE_BONE) or o in DISEASE_SOFT


def unexplained_summary(components: list[dict]) -> dict:
    """Per-scan unexplained uptake from unexplained_pass components, both definitions.

    Args:
        components: rows of drive_sync/eval/unexplained.csv for one scan (organ, vol_ml, head_neck).
    Returns:
        {unexplained_ml, unexplained_n} at disease sites (QC 1.1) and {unexplained_ml_v10, unexplained_n_v10}
        (QC 1.0: every component outside the head/neck), volumes in mL.
    """
    body = [c for c in components if not c["head_neck"]]  # QC 1.0 population
    site = [c for c in body if disease_site(c["organ"])]  # QC 1.1 population
    return {"unexplained_ml": sum(c["vol_ml"] for c in site), "unexplained_n": len(site),
            "unexplained_ml_v10": sum(c["vol_ml"] for c in body), "unexplained_n_v10": len(body)}


def tracer_qc(tracer: str, model_rows: list[dict], scan: dict | None) -> dict:
    """QC for one tracer.

    Args:
        tracer: 'PSMA' or 'FDG'.
        model_rows: the model's lesions for this tracer (anatomy rows: id, organ, vol_ml).
        scan: unexplained_pass scan summary (unexplained_ml, unexplained_n, cutoff_suv) or None if not computed yet.
    Returns:
        {status: ok|check|flag, flags: [{flag, detail}], model_n, model_ml, unexplained_ml}.
    """
    flags = []
    n, ml = len(model_rows), sum(r["vol_ml"] for r in model_rows)
    if n == 0:
        flags.append({"flag": "no_lesions", "level": "flag", "detail": "no lesion segmented: absence of disease cannot be confirmed"})
    un = None if scan is None else scan["unexplained_ml"]
    if un is not None and un >= UNEXPLAINED_MIN_ML and un >= UNEXPLAINED_FRAC * ml:
        flags.append({"flag": "unexplained_uptake", "level": "flag",
                      "detail": f"{un:.1f} mL above SUV {scan['cutoff_suv']:.2f} in bone, prostate or soft tissue outside the "
                                f"model outline ({scan['unexplained_n']} regions), vs {ml:.1f} mL segmented"})
    phys = [r for r in model_rows if r["organ"].startswith(PHYSIO[tracer])]
    if phys:
        flags.append({"flag": "physiological_site", "level": "check",
                      "detail": f"{len(phys)} model lesion(s) in organs with normal uptake: " +
                                ", ".join(f"{r['id']} ({r['organ']})" for r in phys[:6])})
    status = "flag" if any(f["level"] == "flag" for f in flags) else "check" if flags else "ok"
    return {"status": status, "flags": flags, "model_n": n, "model_ml": round(ml, 1),
            "unexplained_ml": None if un is None else round(un, 1),
            # QC 1.0 value kept for the before/after comparison in eval_qc (never shown to MedGemma)
            "unexplained_ml_v10": None if scan is None else round(scan.get("unexplained_ml_v10", un), 1),
            "unexplained_n": None if scan is None else scan.get("unexplained_n"),
            "unexplained_n_v10": None if scan is None else scan.get("unexplained_n_v10")}  # region counts quoted in flag text


def qc_as_shown(qc: dict, prompt_version: str) -> dict:
    """The quality-control numbers a report of this prompt version was given, for TheraTrace-Check's allowed values.

    Args:
        qc: pipeline_qc output (QC 1.1, with the QC 1.0 volumes kept).  prompt_version: report's prompt version.
    Returns:
        {tracer: {model_n, model_ml, unexplained_ml, unexplained_n}} with QC 1.0 volumes for prompt 4.0 (E29),
        QC 1.1 volumes otherwise. Volumes in mL.
    """
    old = str(prompt_version) == "4.0"  # v4.0 reports were generated before the QC 1.1 correction
    return {t: {"model_n": q["model_n"], "model_ml": q["model_ml"],
                "unexplained_ml": q["unexplained_ml_v10"] if old else q["unexplained_ml"],
                "unexplained_n": q["unexplained_n_v10"] if old else q["unexplained_n"]} for t, q in qc["tracers"].items()}


def pipeline_qc(model_psma: list[dict], model_fdg: list[dict], scans: dict, case: dict) -> dict:
    """Pipeline-level QC for one patient (model outlines only).

    Args:
        model_psma, model_fdg: model lesion rows per tracer.  scans: {tracer: scan summary or None}.
        case: report_v2 case built from the same model outlines (trace, registration).
    Returns:
        {qc_version, status: AUTO|REVIEW, reasons, tracers: {tracer: tracer_qc}, registration}.
    """
    tr = {"PSMA": tracer_qc("PSMA", model_psma, scans.get("PSMA")), "FDG": tracer_qc("FDG", model_fdg, scans.get("FDG"))}
    reasons = [f"{t}: {f['flag']}" for t, q in tr.items() for f in q["flags"] if f["level"] == "flag"]
    reasons += [f"{r['rule']}: indeterminate" for r in case["trace"] if r["decision"] == "indeterminate"]
    reg = case["registration"]["flag"]
    out = {"qc_version": QC_VERSION, "status": "REVIEW" if reasons else "AUTO", "reasons": reasons, "tracers": tr,
           "registration": reg}
    log.info("pipeline_qc: %s %s", out["status"], reasons)
    return out
