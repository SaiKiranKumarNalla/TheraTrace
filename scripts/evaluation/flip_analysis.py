"""Eligibility decision flips: every patient where the model decision differs from the expert, with a rule-based cause.

Rules: TheraP, VISION, FDG_screen from petct.eligibility.evaluate at the main setting (1 mL cut, 10 mm margin);
sources raw and harmonised. Writes docs/eligibility_flips.csv (one row per flip) and
docs/eligibility_flips.md (cause x rule x source counts + 5 example rows).

Cause assignment (checked in this order, documented for reproducibility):
1. "registration" — the discordance criterion flipped and organ_dice < 0.65 (misaligned FDG->PSMA mapping
   inflates apparent FDG+/PSMA- volume).
2. "borderline" — a flipped criterion whose expert and model values both lie within 20% of the criterion
   threshold on either side (small numeric margin, not a systematic error).
3. discordance flips: "fdg_bone_fp" if FDG false-positive volume in totseg bone labels (vertebrae, ribs,
   sacrum, hips, femurs, humerus, scapula, clavicula, sternum, skull — ids derived from
   data_meta/totseg_v2_total_labels.json by name) is >= 50% of total FDG FP volume and the model shows more
   discordance than the expert; else "fdg_other_fp" (model > expert) or "missed_fdg" (model < expert).
4. PSMA-side flips (SUVmax / measurable-count criteria): "psma_missed_lesion" if the model value is below the
   expert value, "psma_extra_lesion" if above.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "src")  # petct on path when run from repo root
sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling scripts importable in tests too
from petct.eligibility import evaluate

DISC = "drive_sync/eval/discordance.csv"
SCANS = "drive_sync/eval/deep_psma_scan_metrics_v2.csv"
LABELS_JSON = Path(__file__).resolve().parents[2] / "data_meta" / "totseg_v2_total_labels.json"
CUT_ML, MARGIN_MM = 1.0, 10  # main eligibility setting
DISC_MARK = "FDG+/PSMA-"  # substring identifying the discordance criterion in the trace

# totseg v2 name prefixes/exact names that count as bone (user-specified list)
BONE_NAME_KEYS = ("vertebrae", "rib_", "sacrum", "hip_", "femur_", "humerus_", "scapula_", "clavicula_", "sternum", "skull")


def bone_label_ids(labels: dict) -> set[int]:
    """Totalsegmentator v2 label ids whose name is a bone, derived from the json by name.

    Args:
        labels: mapping label id (str) -> organ name, as in data_meta/totseg_v2_total_labels.json.
    Returns:
        Set of integer label ids (e.g. 25 sacrum, 26-50 vertebrae, 91 skull, 92-115 ribs, 116 sternum).
    """
    return {int(i) for i, name in labels.items() if name.startswith(BONE_NAME_KEYS)}


def fdg_bone_fp_fraction(scans: pd.DataFrame, bone_ids: set[int]) -> dict:
    """Per-patient share of FDG false-positive volume (mL) that lies in bone labels.

    Args:
        scans: deep_psma_scan_metrics_v2.csv; the FDG row per patient carries fp_ml_by_organ
            as a JSON dict {totseg label id (str): mL}.
        bone_ids: bone label ids from bone_label_ids.
    Returns:
        dict patient -> bone FP mL / total FP mL (0.0 when the patient has no FDG FP).
    """
    out = {}
    for r in scans[scans.tracer == "FDG"].itertuples():
        by_organ = json.loads(r.fp_ml_by_organ)  # {label id str: fp volume mL}
        total = sum(by_organ.values())
        bone = sum(v for k, v in by_organ.items() if int(k) in bone_ids)  # only bone-labelled FP counts
        out[r.patient] = bone / total if total > 0 else 0.0
    return out


def meas(r, src):
    """Measurement dict for eligibility.evaluate from one discordance.csv row (volumes mL, SUV SUVbw g/mL)."""
    return dict(psma_suvmax=r[f"{src}_psma_suvmax"], min_lesion_suvmax=r[f"{src}_min_lesion_suvmax"],
                n_measurable=r[f"{src}_n_measurable"], n_lesions_below_liver=r[f"{src}_n_lesions_below_liver"],
                liver_suvmean=r["psma_liver_suvmean"],
                **{f"discordant_ml_m{k}": r[f"{src}_discordant_ml_m{k}"] for k in (5, 10, 15)})


def _direction(flips) -> int:
    """Sign of (model - expert) over flipped non-discordance criteria: +1 model higher, -1 model lower.

    NaN values (e.g. min_lesion_suvmax with 0 measurable lesions) are resolved by which side is NaN:
    model NaN means the model missed the lesion (-1), expert NaN means the model found an extra one (+1).
    """
    diffs = [f["model_value"] - f["expert_value"] for f in flips
             if np.isfinite(f["model_value"]) and np.isfinite(f["expert_value"])]
    if not diffs:  # only NaN-vs-finite flips remain
        for f in flips:
            if np.isnan(f["model_value"]) and np.isfinite(f["expert_value"]):
                return -1
            if np.isnan(f["expert_value"]) and np.isfinite(f["model_value"]):
                return 1
        return 0
    return 1 if sum(diffs) >= 0 else -1


def classify_cause(flips, organ_dice: float, bone_frac: float) -> str:
    """Assign one cause string to a flip, in the documented check order.

    Args:
        flips: list of dicts with keys criterion (str), threshold (float), expert_value, model_value
            (criterion units; discordance in mL, SUV in SUVbw g/mL, counts unitless).
        organ_dice: FDG->PSMA organ-mask Dice of the patient (unitless).
        bone_frac: share of FDG FP volume in bone labels (0..1), from fdg_bone_fp_fraction.
    Returns:
        One of registration / borderline / fdg_bone_fp / fdg_other_fp / missed_fdg /
        psma_missed_lesion / psma_extra_lesion.
    """
    disc = [f for f in flips if DISC_MARK in f["criterion"]]  # the discordance criterion(s)
    if disc and organ_dice < 0.65:  # checked first: a bad mapping dominates any volume-based cause
        return "registration"
    for f in flips:  # checked second: values straddling the threshold within 20% are numeric noise
        t = f["threshold"]
        if t > 0 and abs(f["expert_value"] - t) <= 0.2 * t and abs(f["model_value"] - t) <= 0.2 * t:
            return "borderline"
    if disc:  # discordance flip: direction decides the cause
        f = disc[0]
        if f["model_value"] > f["expert_value"]:  # model reports more FDG+/PSMA- than expert
            return "fdg_bone_fp" if bone_frac >= 0.5 else "fdg_other_fp"
        return "missed_fdg"
    return "psma_missed_lesion" if _direction(flips) < 0 else "psma_extra_lesion"


def flip_rows(d: pd.DataFrame, scans: pd.DataFrame, bone_ids: set[int],
              cut_ml: float = CUT_ML, margin_mm: int = MARGIN_MM) -> pd.DataFrame:
    """All decision flips (model != expert) per rule x source, with flipped criteria and cause.

    Args:
        d: discordance.csv (100 patients, asserted by caller).
        scans: deep_psma_scan_metrics_v2.csv (for FDG FP-by-organ).
        bone_ids: bone label ids.
        cut_ml: discordant-volume cut (mL). margin_mm: registration margin (mm).
    Returns:
        DataFrame with columns patient, rule, source, expert_decision, model_decision,
        flipped_criteria, expert_value, model_value, cause.
    """
    bone_frac = fdg_bone_fp_fraction(scans, bone_ids)
    rows = []
    for _, r in d.iterrows():
        traces = {src: {t["rule"]: t for t in evaluate(meas(r, src), cut_ml, margin_mm, therap="all_measurable")}
                  for src in ("expert", "raw", "harm")}
        for rule in ("TheraP", "VISION", "FDG_screen"):
            for src in ("raw", "harm"):
                te, tm = traces["expert"][rule], traces[src][rule]
                if te["decision"] == tm["decision"]:
                    continue  # only flips are reported
                ce = {c["criterion"]: c for c in te["criteria"]}
                flips = []
                for c in tm["criteria"]:  # a criterion flips when its pass flag differs from the expert's
                    e = ce[c["criterion"]]
                    if e["pass"] != c["pass"]:
                        flips.append(dict(criterion=c["criterion"], threshold=c["threshold"],
                                          expert_value=e["value"], model_value=c["value"]))
                rows.append(dict(patient=r.patient, rule=rule, source=src,
                                 expert_decision=te["decision"], model_decision=tm["decision"],
                                 flipped_criteria="; ".join(f["criterion"] for f in flips),
                                 expert_value="; ".join(f"{f['expert_value']:.3g}" for f in flips),
                                 model_value="; ".join(f"{f['model_value']:.3g}" for f in flips),
                                 cause=classify_cause(flips, r.organ_dice, bone_frac.get(r.patient, 0.0))))
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame, index_name: str) -> list[str]:
    """Render a small DataFrame as a GitHub-markdown table (no tabulate dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join([index_name] + cols) + " |", "|" + "|".join(["---"] * (len(cols) + 1)) + "|"]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [str(v) for v in row]) + " |")
    return lines


def main():
    d = pd.read_csv(DISC)
    scans = pd.read_csv(SCANS)
    assert len(d) == 100, f"expected 100 patients in {DISC}, got {len(d)} (E19)"
    assert len(scans) == 200, f"expected 200 scans in {SCANS}, got {len(scans)} (E19)"
    print(f"patients: {len(d)} (assert 100 OK), scans: {len(scans)} (assert 200 OK)")

    bone_ids = bone_label_ids(json.loads(LABELS_JSON.read_text()))
    flips = flip_rows(d, scans, bone_ids)
    flips.to_csv("docs/eligibility_flips.csv", index=False)
    print(f"flips: {len(flips)} rows -> docs/eligibility_flips.csv")

    counts = flips.pivot_table(index="cause", columns=["rule", "source"], values="patient", aggfunc="count", fill_value=0) if len(flips) else pd.DataFrame()
    if len(counts):
        counts.columns = [f"{r}|{s}" for r, s in counts.columns]
    md = ["# Eligibility flips: cause x rule x source", ""]
    md += md_table(counts, "cause") if len(counts) else ["no flips"]
    md += ["", "## Examples (one per cause, by priority: borderline, registration, fdg_*, psma_*)", ""]
    priority = ["borderline", "registration", "fdg_bone_fp", "fdg_other_fp", "missed_fdg", "psma_extra_lesion", "psma_missed_lesion"]
    if len(flips):
        flips["_p"] = flips.cause.map({c: i for i, c in enumerate(priority)})
        examples = flips.sort_values("_p").drop_duplicates("cause").head(5)
        md += md_table(examples[["patient", "rule", "source", "expert_decision", "model_decision", "flipped_criteria", "cause"]], "row")
    else:
        md += ["no flips"]
    open("docs/eligibility_flips.md", "w").write("\n".join(md) + "\n")
    print(f"counts table and examples -> docs/eligibility_flips.md ({len(counts)} causes)")


if __name__ == "__main__":  # main guard so tests can import the pure functions above
    main()
