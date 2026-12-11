"""Reporter v2: per-patient case (lesions with anatomy, criteria, sensitivity, registration), template text and
MedGemma prompt.

Division of labour (the point of the design):
- Code (``template_text``) writes every number and every decision. It is faithful by construction.
- MedGemma (``build_messages_v2``) sees the labelled PSMA/FDG MIP and the lesion lists and writes only words:
  anatomical findings, a per-rule explanation by location (citing lesion IDs), and data issues. It is told to write
  no numbers, so any number in its text is a violation (``petct.check.check_anatomy``).
"""
from __future__ import annotations

import base64  # MIP PNG -> prompt payload
import json  # strict JSON for the prompt
import math  # isfinite

from petct.eligibility import MAX_TARGETS, TARGET_MIN_AXIS_MM, evaluate, therap_targets

PROMPT_VERSION = "2.0"
CUTS_ML = (0.5, 1.0, 5.0)  # FDG+/PSMA- cut-offs of the sensitivity grid (mL)
MARGINS_MM = (5, 10, 15)  # registration margins of the sensitivity grid (mm)
MAIN = (1.0, 10)  # main setting: 1 mL cut-off, 10 mm margin
LOW_REG_DICE = 0.659  # cohort 25th percentile of organ Dice (discordance.csv): below -> registration flagged


def pretty_organ(name: str) -> str:
    """Readable organ name: 'vertebrae_T5' -> 'T5 vertebra', 'rib_right_4' -> 'right rib 4', 'hip_left' -> 'left hip'."""
    if name.startswith("vertebrae_"):
        return f"{name.split('_')[1]} vertebra"
    if name == "soft_tissue":
        return "soft tissue (no organ label; possible lymph node)"  # totseg 'total' has no lymph-node class
    parts = name.split("_")
    side = [p for p in parts if p in ("left", "right")]
    rest = [p for p in parts if p not in ("left", "right")]
    return " ".join(side + rest)


def _f(x, nd=1):
    """Round to nd decimals; None for missing/non-finite (keeps the JSON strict)."""
    return round(float(x), nd) if x is not None and math.isfinite(float(x)) else None


def measurements(row, src: str, lesions=None) -> dict:
    """The evaluate() input for one label source from a discordance(-like) row (SUVbw, mL).

    Args:
        row: discordance row.  src: label source.
        lesions: iterable of (SUVmax, in-plane long axis mm) for this source's PSMA lesions -> RECIST-like TheraP
            targets (rules 2.0). None -> n_targets 0 (only valid with evaluate(..., therap="all_measurable")).
    """
    n_t, t_min = therap_targets(lesions or [])  # fdg_n_lesions is added by build_case (rules 2.1)
    return dict(psma_suvmax=row[f"{src}_psma_suvmax"], min_lesion_suvmax=row[f"{src}_min_lesion_suvmax"],
                n_targets=n_t, target_min_suvmax=t_min,
                n_measurable=row[f"{src}_n_measurable"], n_lesions_below_liver=row[f"{src}_n_lesions_below_liver"],
                liver_suvmean=row["psma_liver_suvmean"],
                **{f"discordant_ml_m{k}": row[f"{src}_discordant_ml_m{k}"] for k in MARGINS_MM})


def sensitivity(m: dict) -> dict[str, list[str]]:
    """Settings of the 3x3 grid where each rule's decision differs from the main setting.

    Args:
        m: measurements dict for evaluate().
    Returns:
        {rule: ["0.5 mL / 5 mm -> ineligible", ...]}; an empty list means the decision is stable.
    """
    main = {r["rule"]: r["decision"] for r in evaluate(m, *MAIN)}
    out = {k: [] for k in main}
    for c in CUTS_ML:
        for mm in MARGINS_MM:
            if (c, mm) == MAIN:
                continue
            for r in evaluate(m, c, mm):
                if r["decision"] != main[r["rule"]]:
                    out[r["rule"]].append(f"{c:g} mL / {mm} mm -> {r['decision']}")
    return out


def build_case(pid: str, src: str, row, psma_rows: list[dict], fdg_rows: list[dict], mip_png: str | None) -> dict:
    """Everything known about one patient x label source, JSON-serialisable.

    Args:
        pid: patient id.  src: label source (expert/raw/harm/harm_nx).
        row: discordance row holding f"{src}_*" measurements plus organ_dice and psma_liver_suvmean.
        psma_rows, fdg_rows: anatomy_pass rows for this patient and source.
        mip_png: path of the labelled MIP (None -> text-only case).
    Returns:
        dict with patient, source, measurements, trace (main setting), sensitivity, registration, psma_lesions,
        fdg_lesions, mip_png.
    """
    m = measurements(row, src, [(r["suv_max"], r["long_axis_mm"]) for r in psma_rows])  # targets from the same rows
    m["fdg_n_lesions"] = len(fdg_rows)  # rules 2.1: empty FDG segmentation -> FDG criterion not assessable
    targets = {r["id"] for r in sorted([r for r in psma_rows if r["long_axis_mm"] >= TARGET_MIN_AXIS_MM],
                                       key=lambda r: -r["long_axis_mm"])[:MAX_TARGETS]}  # same selection as therap_targets
    reg = _f(row["organ_dice"], 3)
    psma = [{"id": r["id"], "site": pretty_organ(r["organ"]), "region": "soft_tissue" if r["organ"] == "soft_tissue" else r["region"],
             "suv_max": _f(r["suv_max"]), "vol_ml": _f(r["vol_ml"]), "long_axis_mm": _f(r["long_axis_mm"], 0),
             "measurable": bool(r["measurable"]), "therap_target": r["id"] in targets,
             "below_suvmax_10": bool(r["below_10"]), "at_or_below_liver": bool(r["below_liver"])} for r in psma_rows]
    fdg = [{"id": r["id"], "site": pretty_organ(r["organ"]), "region": "soft_tissue" if r["organ"] == "soft_tissue" else r["region"],
            "fdg_suv_max": _f(r["fdg_suv_max"]), "vol_ml": _f(r["vol_ml"]), "outside_psma_ml": _f(r["discordant_ml"], 2),
            "status": r["status"]} for r in fdg_rows]
    return {"patient": pid, "source": src,
            "measurements": {k: _f(v, 2) for k, v in m.items()},  # NaN target SUVmax (no targets) -> None
            "trace": evaluate(m, *MAIN), "sensitivity": sensitivity(m),
            "registration": {"organ_dice": reg, "flag": "low" if reg is not None and reg < LOW_REG_DICE else "ok"},
            "psma_lesions": psma, "fdg_lesions": fdg, "mip_png": mip_png}


def template_text(case: dict) -> str:
    """Deterministic numeric summary: burden, criteria with values, sensitivity, registration. No LLM involved."""
    m, P, F = case["measurements"], case["psma_lesions"], case["fdg_lesions"]
    regions = sorted({p["region"] for p in P})
    disc = [f for f in F if f["status"] == "discordant"]
    lines = [f"PSMA: {len(P)} lesions ({sum(p['measurable'] for p in P)} measurable >= 0.5 mL; "
             f"{sum(p['therap_target'] for p in P)} TheraP target lesions: {', '.join(p['id'] for p in P if p['therap_target']) or 'none'}) "
             f"in {', '.join(regions) or 'no region'}; "
             f"SUVmax {m['psma_suvmax']}; liver SUVmean {m['liver_suvmean']}.",
             f"FDG: {len(F)} lesions, {len(disc)} FDG+/PSMA- ({', '.join(f['id'] + ' ' + f['site'] for f in disc) or 'none'}); "
             f"FDG+/PSMA- volume {m['discordant_ml_m10']} mL at the 10 mm margin.", "", "Criteria (1 mL cut-off, 10 mm margin):"]
    for r in case["trace"]:
        crit = "; ".join(f"{c['criterion']}: {c['value']:g} vs {c['threshold']:g} -> {'met' if c['pass'] else 'NOT ASSESSABLE' if c['pass'] is None else 'NOT met'}" for c in r["criteria"])
        lines.append(f"  {r['rule']}: {r['decision'].upper()} ({crit})")
    lines += ["", "Sensitivity:"]
    for rule, ch in case["sensitivity"].items():
        lines.append(f"  {rule}: {'stable across all 9 settings' if not ch else 'changes at ' + ', '.join(ch)}")
    reg = case["registration"]
    lines.append(f"Registration PSMA<->FDG organ Dice {reg['organ_dice']} ({reg['flag']}).")
    return "\n".join(lines)


SYSTEM_V2 = (
    "You are a nuclear medicine physician assistant preparing the anatomical part of a PSMA + FDG PET/CT report for a "
    "177Lu-PSMA tumour board.\n"
    "You get: an image with two coronal maximum-intensity projections (left PSMA, right FDG mapped onto the PSMA scan). "
    "Contours: green = PSMA lesion meeting the lesion criteria, orange = PSMA lesion below SUVmax 10 or at/below liver, "
    "blue = FDG lesion matched by PSMA, red = FDG lesion outside PSMA (FDG+/PSMA-). Labels P1.. and F1.. match DATA.\n"
    "DATA holds every lesion (site, flags), the eligibility decisions with each criterion, the sensitivity of each "
    "decision to cut-off and registration margin, and the registration quality.\n"
    "Rules:\n"
    "- Write NO numbers at all (no SUV, volumes, counts or thresholds); the numeric table is produced separately. "
    "Refer to lesions by their ID and site, e.g. 'P2 (T5 vertebra)'.\n"
    "- The decisions in DATA are final; explain them, do not change them.\n"
    "- Describe only what DATA or the image supports.\n"
    "Output exactly these sections:\n"
    "ANATOMY: distribution of PSMA disease by region, which FDG lesions are concordant, where FDG+/PSMA- disease is.\n"
    "CRITERIA: one line per rule, 'TheraP: <eligible|ineligible> — <explanation by location citing lesion IDs>', "
    "then VISION and FDG_screen the same way; mention when a decision is sensitive to the margin or cut-off and why "
    "(for example a lesion at the edge of a PSMA lesion).\n"
    "DATA ISSUES: contours that may be physiological uptake rather than disease (cite IDs and the organ), "
    "registration concerns, contours that do not match the image; or 'none'."
)


def build_messages_v2(case: dict, with_image: bool = True) -> list[dict]:
    """Chat messages for one case; the image goes before the text, as the MedGemma 2 card recommends.

    Args:
        case: build_case output.  with_image: False -> text-only arm (same DATA, no MIP).
    Returns:
        transformers chat messages; the image entry carries base64 PNG under "image_b64" (decoded in the container).
    Raises:
        ValueError: non-finite numbers in DATA.
    """
    data = {k: v for k, v in case.items() if k not in ("mip_png", "patient")}  # no file paths or identifiers
    text = f"DATA:\n{json.dumps(data, allow_nan=False, separators=(',', ':'))}\n\nWrite the three sections."
    content = []
    if with_image and case.get("mip_png"):
        content.append({"type": "image", "image_b64": base64.b64encode(open(case["mip_png"], "rb").read()).decode()})
    content.append({"type": "text", "text": text})
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM_V2}]}, {"role": "user", "content": content}]


# ---------------------------------------------------------------------------------------------------------------
# v3: PET2Rep-style head-to-toe report (zero-shot), organ uptake for both tracers, three images, numbers allowed
# ---------------------------------------------------------------------------------------------------------------
PROMPT_VERSION_V3 = "3.0"

# (report region, organ group, predicate on the totseg name), in head-to-toe reading order.
ORGAN_GROUPS = [
    ("Head and neck", "brain", lambda n: n == "brain"),
    ("Head and neck", "thyroid", lambda n: n == "thyroid_gland"),
    ("Thorax", "lungs", lambda n: n.startswith("lung_")),
    ("Thorax", "heart", lambda n: n == "heart"),
    ("Thorax", "blood pool (aorta)", lambda n: n == "aorta"),
    ("Thorax", "oesophagus", lambda n: n == "esophagus"),
    ("Abdomen", "liver", lambda n: n == "liver"),
    ("Abdomen", "gallbladder", lambda n: n == "gallbladder"),
    ("Abdomen", "spleen", lambda n: n == "spleen"),
    ("Abdomen", "pancreas", lambda n: n == "pancreas"),
    ("Abdomen", "adrenal glands", lambda n: n.startswith("adrenal_gland")),
    ("Abdomen", "kidneys", lambda n: n in ("kidney_left", "kidney_right")),
    ("Abdomen", "stomach", lambda n: n == "stomach"),
    ("Abdomen", "bowel", lambda n: n in ("duodenum", "small_bowel", "colon")),
    ("Pelvis", "urinary bladder", lambda n: n == "urinary_bladder"),
    ("Pelvis", "prostate", lambda n: n == "prostate"),
    ("Skeleton", "skull", lambda n: n == "skull"),
    ("Skeleton", "cervical spine", lambda n: n.startswith("vertebrae_C")),
    ("Skeleton", "thoracic spine", lambda n: n.startswith("vertebrae_T")),
    ("Skeleton", "lumbar spine", lambda n: n.startswith("vertebrae_L")),
    ("Skeleton", "sacrum", lambda n: n in ("sacrum", "vertebrae_S1")),
    ("Skeleton", "ribs and sternum", lambda n: n.startswith("rib_") or n in ("sternum", "costal_cartilages")),
    ("Skeleton", "shoulder girdle", lambda n: n.startswith(("scapula_", "clavicula_"))),
    ("Skeleton", "pelvic bones", lambda n: n.startswith("hip_")),
    ("Skeleton", "long bones", lambda n: n.startswith(("femur_", "humerus_"))),
    ("Soft tissue", "soft tissue / lymph nodes (no organ label)", lambda n: n == "soft_tissue"),
]


def organ_group(name: str) -> tuple[str, str] | None:
    """(region, group) for a totseg organ name, or None for structures not reported (vessels, muscles)."""
    return next(((r, g) for r, g, f in ORGAN_GROUPS if f(name)), None)


def organ_table(organ_rows: list[dict], psma_rows: list[dict], fdg_rows: list[dict]) -> list[dict]:
    """Head-to-toe organ table: background uptake per tracer plus the lesion IDs found in each organ group.

    Args:
        organ_rows: anatomy_organs.csv rows for one patient (tracer, organ, suv_mean, suv_max, vol_ml).
        psma_rows, fdg_rows: anatomy lesion rows for one source (organ, id).
    Returns:
        Rows in reading order {region, organ, psma_suv_mean, psma_suv_max, fdg_suv_mean, fdg_suv_max,
        psma_lesions, fdg_lesions}; SUVmean is volume-weighted over the group's structures, SUVmax the maximum.
        Groups with no data at all are omitted.
    """
    out = []
    for region, group, _ in ORGAN_GROUPS:
        row = {"region": region, "organ": group}
        for tr in ("PSMA", "FDG"):
            g = [r for r in organ_rows if r["tracer"] == tr and organ_group(r["organ"]) == (region, group)]
            vol = sum(r["vol_ml"] for r in g)
            row[f"{tr.lower()}_suv_mean"] = _f(sum(r["suv_mean"] * r["vol_ml"] for r in g) / vol) if vol else None
            row[f"{tr.lower()}_suv_max"] = _f(max(r["suv_max"] for r in g)) if g else None
        row["psma_lesions"] = [r["id"] for r in psma_rows if organ_group(r["organ"]) == (region, group)]
        row["fdg_lesions"] = [r["id"] for r in fdg_rows if organ_group(r["organ"]) == (region, group)]
        if row["psma_suv_mean"] is not None or row["fdg_suv_mean"] is not None or row["psma_lesions"] or row["fdg_lesions"]:
            out.append(row)
    return out


SYSTEM_V3 = (
    "You are a nuclear medicine physician writing a combined PSMA and FDG PET/CT report for a tumour board deciding on "
    "177Lu-PSMA therapy in metastatic castration-resistant prostate cancer.\n"
    "Images: (1) coronal maximum-intensity projections, left PSMA, right FDG mapped onto the PSMA scan; contours: green = "
    "PSMA lesion meeting the lesion criteria, orange = PSMA lesion below SUVmax 10 or at/below liver, blue = FDG lesion "
    "with PSMA match, red = FDG lesion outside PSMA disease (FDG+/PSMA-); labels P1.. and F1.. match DATA. "
    "(2) PSMA PET/CT fusion, three coronal slices. (3) FDG PET/CT fusion, three coronal slices.\n"
    "DATA: organ-by-organ background uptake (SUVmean, SUVmax, lesions excluded) for both tracers with the lesion IDs in "
    "each organ; every lesion; the eligibility decision for each rule with its criteria; how each decision changes "
    "with the FDG+/PSMA- cut-off and registration margin; registration quality between the two scans.\n"
    "The eligibility decisions in DATA are computed by validated code and are final; explain them, do not change them. "
    "Base every statement on the images and DATA.\n"
    "Write the report with these sections:\n"
    "PSMA FINDINGS: head to toe (head and neck, thorax, abdomen, pelvis, skeleton, soft tissue/lymph nodes): for each "
    "region, physiological uptake and any lesions with their IDs.\n"
    "FDG FINDINGS: the same, head to toe.\n"
    "CONCORDANCE: which FDG lesions match PSMA disease and where FDG+/PSMA- disease is.\n"
    "IMPRESSION: disease extent and pattern.\n"
    "ELIGIBILITY: one line per rule, exactly 'TheraP: <eligible|ineligible> — <explanation by location citing lesion IDs>', "
    "then 'VISION: ...' and 'FDG_screen: ...'; say when a decision depends on the cut-off or margin, and why.\n"
    "DATA ISSUES: contours that look like physiological uptake rather than disease (cite IDs and organ), registration "
    "concerns, contours that do not match the images; or 'none'."
)


def build_case_v3(case: dict, organ_rows: list[dict], psma_rows: list[dict], fdg_rows: list[dict],
                  fused: dict[str, str | None]) -> dict:
    """Add the v3 inputs (organ table, fused-slice paths) to a build_case output."""
    return {**case, "organs": organ_table(organ_rows, psma_rows, fdg_rows), "fused_png": fused}


def build_messages_v3(case: dict) -> list[dict]:
    """Chat messages for prompt v3: three images (MIP, PSMA fusion, FDG fusion) before the DATA text.

    Raises:
        ValueError: non-finite numbers in DATA.
    """
    data = {k: v for k, v in case.items() if k not in ("mip_png", "fused_png", "patient", "source")}
    text = f"DATA:\n{json.dumps(data, allow_nan=False, separators=(',', ':'))}\n\nWrite the report."
    imgs = [case.get("mip_png"), (case.get("fused_png") or {}).get("PSMA"), (case.get("fused_png") or {}).get("FDG")]
    content = [{"type": "image", "image_b64": base64.b64encode(open(p, "rb").read()).decode()} for p in imgs if p]
    content.append({"type": "text", "text": text})
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM_V3}]}, {"role": "user", "content": content}]


def _failing_ids(case: dict, criterion: str) -> list[str]:
    """Lesion IDs that explain a failing criterion (same evidence as check.check_anatomy's location check)."""
    P, F = case["psma_lesions"], case["fdg_lesions"]
    if criterion.startswith("target lesions"):
        return [p["id"] for p in P if p["therap_target"] and (p["suv_max"] or 99.0) < 10]
    if criterion.startswith("all measurable"):
        return [p["id"] for p in P if p["below_suvmax_10"]]
    if criterion.startswith("FDG+/PSMA-"):
        return [f["id"] for f in F if f["status"] == "discordant"]
    if criterion.startswith("no measurable lesion with SUVmax <= liver"):
        return [p["id"] for p in P if p["at_or_below_liver"]]
    return []


def template_v3(case: dict) -> str:
    """Deterministic v3-format report (the no-LLM baseline arm): head-to-toe lesion lists by organ, concordance,
    impression, eligibility lines citing the failing lesions, data issues. Every word comes from the case.

    Args:
        case: build_case_v3 output (needs 'organs').
    Returns:
        Report text with the v3 section headers, parseable by petct.check.check_anatomy(numbers="check").
    """
    les = {l["id"]: l for l in case["psma_lesions"] + case["fdg_lesions"]}

    def findings(tr: str) -> list[str]:
        """One line per region listing organs with lesions as 'site (IDs)'."""
        key, out = f"{tr.lower()}_lesions", []
        for region in dict.fromkeys(o["region"] for o in case["organs"]):
            parts = [", ".join(f"{les[i]['site'].split(' (')[0]} ({i})" for i in o[key])
                     for o in case["organs"] if o["region"] == region and o[key]]
            out.append(f"{region}: " + ("; ".join(parts) if parts else "no lesions") + ".")
        return out

    F = case["fdg_lesions"]
    disc = [f for f in F if f["status"] == "discordant"]
    regions = sorted({p["region"] for p in case["psma_lesions"]})
    lines = ["PSMA FINDINGS:", *findings("PSMA"), "FDG FINDINGS:", *findings("FDG"), "CONCORDANCE:",
             (f"{len(F) - len(disc)} of {len(F)} FDG lesions are concordant with PSMA disease. " if F else "No FDG lesions. ") +
             ("FDG+/PSMA- disease: " + ", ".join(f"{f['site'].split(' (')[0]} ({f['id']})" for f in disc) + "."
              if disc else "No FDG+/PSMA- disease."),
             "IMPRESSION:", f"{len(case['psma_lesions'])} PSMA lesions in {', '.join(regions) or 'no region'}.", "ELIGIBILITY:"]
    for r in case["trace"]:
        fails = [c for c in r["criteria"] if not c["pass"]]
        if not fails:
            reason = "all criteria met"
        else:
            reason = "; ".join(c["criterion"] + (" not assessable (FDG segmentation empty)" if c["pass"] is None else " not met") + (f", failing lesions: {', '.join(_failing_ids(case, c['criterion'])[:5])}"
                                                                if _failing_ids(case, c["criterion"]) else "") for c in fails)  # no '(IDs)' after a phrase: that reads as a site claim
        lines.append(f"{r['rule']}: {r['decision']} — {reason}")
    reg = case["registration"]
    lines += ["DATA ISSUES:", "Registration quality between the scans is low." if reg["flag"] == "low" else "none"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------------
# v3.1: short report (user feedback 2026-12-08: v3 too long, generic, too much data). Only what matters for the
# decision: where the disease is, which lesions decide each rule, what is FDG+/PSMA-, and real caveats.
# ---------------------------------------------------------------------------------------------------------------
PROMPT_VERSION_V31 = "3.1"
MAX_KEY_LESIONS = 8  # hottest PSMA lesions shown besides the deciding ones

SYSTEM_V31 = (
    "You are a nuclear medicine physician writing a SHORT combined PSMA and FDG PET/CT summary for a tumour board "
    "deciding on 177Lu-PSMA therapy in metastatic castration-resistant prostate cancer.\n"
    "Images: (1) coronal maximum-intensity projections, left PSMA, right FDG; contours: green = PSMA lesion meeting the "
    "lesion criteria, orange = PSMA lesion below SUVmax 10 or at/below liver, blue = FDG lesion with PSMA match, red = "
    "FDG+/PSMA- lesion; labels P1.. and F1.. match DATA. (2) PSMA PET/CT fusion. (3) FDG PET/CT fusion.\n"
    "DATA lists disease per site, the lesions that decide each rule, all FDG+/PSMA- lesions, and the rule decisions, "
    "which are final: explain them, do not change them.\n"
    "Rules: at most 150 words in total. Do not describe normal or physiological uptake. Do not list regions without "
    "disease. Do not state that something is absent unless DATA shows it is absent. Cite lesion IDs only where they "
    "matter. Numbers must come from DATA.\n"
    "Sections:\n"
    "FINDINGS: 2-4 sentences: disease pattern and extent (bone / nodes / visceral), dominant sites, any FDG+/PSMA- disease "
    "by site.\n"
    "ELIGIBILITY: exactly one line per rule: 'TheraP: <eligible|ineligible> — <reason naming the deciding lesions and sites>', "
    "then 'VISION: ...' and 'FDG_screen: ...'. Add 'borderline' when DATA marks the decision as sensitive.\n"
    "DATA ISSUES: contours that look physiological or do not match the images, with IDs; otherwise 'none'."
)


def slim_case(case: dict) -> dict:
    """The v3.1 DATA: disease by site, deciding lesions, FDG+/PSMA- lesions, decisions. Drops normal-organ uptake,
    the full lesion list and the 3x3 sensitivity grid (kept only as a 'borderline' flag per rule).

    Args:
        case: build_case_v3 output.
    Returns:
        JSON-serialisable dict (counts and IDs from the case; no new numbers).
    """
    P, F = case["psma_lesions"], case["fdg_lesions"]
    deciding = {i for r in case["trace"] for c in r["criteria"] if not c["pass"] for i in _failing_ids(case, c["criterion"])}
    keep = {p["id"] for p in P[:MAX_KEY_LESIONS]} | {p["id"] for p in P if p["therap_target"]} | deciding  # P sorted by SUVmax
    sites = {}
    for p in P:
        s = sites.setdefault(p["site"].split(" (")[0], {"site": p["site"].split(" (")[0], "region": p["region"], "n_psma": 0, "n_fdg": 0})
        s["n_psma"] += 1
    for f in F:
        s = sites.setdefault(f["site"].split(" (")[0], {"site": f["site"].split(" (")[0], "region": f["region"], "n_psma": 0, "n_fdg": 0})
        s["n_fdg"] += 1
    by_region = {}
    for s in sites.values():
        g = by_region.setdefault(s["region"], {"region": s["region"], "n_psma": 0, "n_fdg": 0, "sites": []})
        g["n_psma"] += s["n_psma"]; g["n_fdg"] += s["n_fdg"]; g["sites"].append(s["site"])
    return {
        "disease_by_region": sorted(by_region.values(), key=lambda g: -(g["n_psma"] + g["n_fdg"])),
        "n_psma_lesions": len(P), "n_fdg_lesions": len(F),
        "key_psma_lesions": [{k: p[k] for k in ("id", "site", "suv_max", "vol_ml", "therap_target", "below_suvmax_10",
                                                "at_or_below_liver")} for p in P if p["id"] in keep],
        "fdg_psma_negative_lesions": [{k: f[k] for k in ("id", "site", "fdg_suv_max", "outside_psma_ml")}
                                      for f in F if f["status"] == "discordant"],
        "liver_suvmean": case["measurements"]["liver_suvmean"],
        "decisions": [{"rule": r["rule"], "decision": r["decision"], "borderline": bool(case["sensitivity"].get(r["rule"])),
                       "criteria": r["criteria"]} for r in case["trace"]],
        "registration": case["registration"]["flag"],
    }


def build_messages_v31(case: dict) -> list[dict]:
    """Chat messages for prompt v3.1: same three images as v3, slim DATA, short-report instructions.

    Raises:
        ValueError: non-finite numbers in DATA.
    """
    text = f"DATA:\n{json.dumps(slim_case(case), allow_nan=False, separators=(',', ':'))}\n\nWrite the summary."
    imgs = [case.get("mip_png"), (case.get("fused_png") or {}).get("PSMA"), (case.get("fused_png") or {}).get("FDG")]
    content = [{"type": "image", "image_b64": base64.b64encode(open(p, "rb").read()).decode()} for p in imgs if p]
    content.append({"type": "text", "text": text})
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM_V31}]}, {"role": "user", "content": content}]


# ---------------------------------------------------------------------------------------------------------------
# v3.2: free-form report (user decision 2026-12-08: "let MedGemma write the way it wants"). Full v3 DATA and images;
# the only constraints are factual (decisions final, numbers from DATA, no absence claims DATA contradicts) plus the
# three closing rule lines the checker parses.
# ---------------------------------------------------------------------------------------------------------------
PROMPT_VERSION_V32 = "3.2"

SYSTEM_V32 = (
    "You are an experienced nuclear medicine physician. Write the PSMA and FDG PET/CT report for this patient with "
    "metastatic castration-resistant prostate cancer, who is being considered for 177Lu-PSMA therapy. Write it the way "
    "you would write a real clinical report: in your own words, structure and level of detail, describing what you see "
    "and what it means.\n"
    "Images: (1) coronal maximum-intensity projections, left PSMA, right FDG mapped onto the PSMA scan; contours: green = "
    "PSMA lesion meeting the lesion criteria, orange = PSMA lesion below SUVmax 10 or at/below liver, blue = FDG lesion "
    "with PSMA match, red = FDG lesion outside PSMA disease (FDG+/PSMA-); labels P1.. and F1.. match DATA. "
    "(2) PSMA PET/CT fusion, three coronal slices. (3) FDG PET/CT fusion, three coronal slices.\n"
    "DATA holds organ background uptake, every lesion with its site and measurements, and the eligibility decision for "
    "each rule with its criteria, computed by validated code.\n"
    "Facts you must respect: the decisions in DATA are final (explain them, do not change them); any number you write "
    "must come from DATA; do not say something is absent when DATA lists it. If anything in the images or DATA looks "
    "wrong or inconsistent, say so.\n"
    "End the report with exactly three lines: 'TheraP: <eligible|ineligible> — <reason>', 'VISION: ... — ...', "
    "'FDG_screen: ... — ...'."
)


def build_messages_v32(case: dict) -> list[dict]:
    """Chat messages for prompt v3.2: same images and DATA as v3, free-form instructions.

    Raises:
        ValueError: non-finite numbers in DATA.
    """
    msgs = build_messages_v3(case)
    msgs[0]["content"][0]["text"] = SYSTEM_V32  # only the instructions differ from v3
    return msgs


# ---------------------------------------------------------------------------------------------------------------
# v4: blind pipeline report (user decision 2026-12-08: the chain runs first without the expert; comparison later).
# MedGemma sees only the model's outlines (harmonised), the fusion images, the model's lesions, the expert-free QC
# flags and the rule decisions; it writes the free-form report and its own QC verdict per tracer.
# ---------------------------------------------------------------------------------------------------------------
PROMPT_VERSION_V4 = "4.0"

SYSTEM_V4 = SYSTEM_V32.replace(
    "DATA holds organ background uptake",
    "The lesion outlines were drawn by an automatic AI segmentation model, not by a physician, and may miss disease or "
    "include normal uptake. DATA also holds automatic quality-control checks: model lesions in organs with normal uptake, "
    "and 'unexplained uptake' (volume above this scan's SUV cut-off outside normal organs and outside the model outlines, "
    "which may be missed disease). DATA holds organ background uptake").replace(
    "End the report with exactly three lines:",
    "Look at the images yourself: is there uptake that looks like disease but has no contour, or a contour on what looks "
    "like normal uptake? Decide for each tracer whether the segmentation can be trusted. End the report with exactly "
    "five lines: 'PSMA QC: <accept|flag> — <reason>', 'FDG QC: <accept|flag> — <reason>', then")


def build_messages_v4(case: dict, qc: dict) -> list[dict]:
    """Chat messages for the blind pipeline report: v3 images and DATA (model outlines) plus the QC block.

    Args:
        case: build_case_v3 output for the model (harmonised) outlines.  qc: pipeline_qc.pipeline_qc output.
    Raises:
        ValueError: non-finite numbers in DATA.
    """
    msgs = build_messages_v3({**case, "quality_control": {t: {"flags": q["flags"], "unexplained_ml": q["unexplained_ml"]}
                                                          for t, q in qc["tracers"].items()}})
    msgs[0]["content"][0]["text"] = SYSTEM_V4
    return msgs


# ---------------------------------------------------------------------------------------------------------------
# v4.1: MedGemma's AUTO/REVIEW decision under three input arms (user decision 2026-12-08). The rule-based checks are
# evaluation baselines; the question is what MedGemma needs to see to decide well:
#   M1 images only (model outlines on MIPs + PET/CT fusions, no numbers)
#   M2 images + DATA (lesions, sites, measurements, rule results), no QC block
#   M3 images + DATA + QC 1.1 (unexplained uptake at disease sites only, lesions in normal-uptake organs)
# v4.0 fed QC 1.0, which was mostly normal anatomy (E29) and made MedGemma flag 94/100. Free-length findings (a 5-sentence
# report originally; length limit removed at the user's request (2026-12-08: "it can write more").
# ---------------------------------------------------------------------------------------------------------------
PROMPT_VERSION_V41 = "4.1"
QC_ARMS = ("M1", "M2", "M3")

_LEGEND = ("Images: (1) coronal maximum-intensity projections, left PSMA, right FDG mapped onto the PSMA scan; contours: "
           "green = PSMA lesion meeting the lesion criteria, orange = PSMA lesion below SUVmax 10 or at/below liver, "
           "blue = FDG lesion with PSMA match, red = FDG lesion outside PSMA disease (FDG+/PSMA-); labels P1.. and F1.. "
           "name the outlined lesions. (2) PSMA PET/CT fusion, three coronal slices. (3) FDG PET/CT fusion, three coronal "
           "slices.\n")
_TASK = ("You are an experienced nuclear medicine physician checking an automatic AI segmentation of PSMA and FDG PET/CT "
         "in a patient with metastatic castration-resistant prostate cancer considered for 177Lu-PSMA therapy. The "
         "outlines were drawn by the AI, not by a physician.\n")
_DECIDE = ("Decide for each tracer whether the segmentation can be trusted for the eligibility decision. Normal "
           "physiological uptake (salivary and lacrimal glands, liver, spleen, kidneys, ureters, bladder, bowel, blood "
           "pool, brain and heart on FDG) is expected and is not a reason to flag. Flag only for a specific finding you "
           "can name: uptake that looks like disease but has no contour (say where), or a contour on clearly normal "
           "uptake that could change a decision. Do not flag for general uncertainty.\n"
           "Write your findings in your own words and at the length you find appropriate, then end with exactly two lines: "
           "'PSMA QC: <accept|flag> — <reason>' and 'FDG QC: <accept|flag> — <reason>'.")
_DATA_NOTE = ("DATA holds organ background uptake, every outlined lesion with its site and measurements, and the "
              "eligibility decision for each rule, computed by validated code. Any number you write must come from DATA.\n")
_QC_NOTE = ("DATA.quality_control holds automatic checks: 'unexplained uptake' = volume above this scan's SUV cut-off in "
            "bone, prostate or soft tissue that the AI did not outline (normal organs are already excluded; a few mL is "
            "common and may be benign), and AI lesions lying in organs with normal uptake.\n")
SYSTEM_QC = {"M1": _TASK + _LEGEND + _DECIDE,
             "M2": _TASK + _LEGEND + _DATA_NOTE + _DECIDE,
             "M3": _TASK + _LEGEND + _DATA_NOTE + _QC_NOTE + _DECIDE}


def build_messages_qc(case: dict, qc: dict, arm: str) -> list[dict]:
    """Chat messages for the v4.1 decision arms (same three images in every arm; DATA and QC depend on the arm).

    Args:
        case: build_case_v3 output for the model (harmonised) outlines.  qc: pipeline_qc output (QC 1.1).
        arm: 'M1' images only, 'M2' images + DATA, 'M3' images + DATA + quality_control.
    Returns:
        [system, user] messages; images are base64 PNG entries decoded on the GPU side.
    Raises:
        ValueError: unknown arm, or non-finite numbers in DATA.
    """
    if arm not in QC_ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    imgs = [case.get("mip_png"), (case.get("fused_png") or {}).get("PSMA"), (case.get("fused_png") or {}).get("FDG")]
    content = [{"type": "image", "image_b64": base64.b64encode(open(p, "rb").read()).decode()} for p in imgs if p]
    data = {k: v for k, v in case.items() if k not in ("mip_png", "fused_png", "patient", "source")}
    if arm == "M3":  # QC 1.1 findings (disease-site unexplained uptake); the QC 1.0 volume is never shown
        data["quality_control"] = {t: {"flags": q["flags"], "unexplained_ml": q["unexplained_ml"]} for t, q in qc["tracers"].items()}
    text = ("Check the segmentation." if arm == "M1" else
            f"DATA:\n{json.dumps(data, allow_nan=False, separators=(',', ':'))}\n\nCheck the segmentation.")
    content.append({"type": "text", "text": text})
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM_QC[arm]}]}, {"role": "user", "content": content}]
