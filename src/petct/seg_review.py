"""Segmentation review: why did the model miss expert lesions? Facts by code, explanation by MedGemma.

Design (same division of labour as the reporter):
- Code (``review_case``) matches every expert lesion to the model output (detected / missed), and tags each missed
  lesion with rule-based probable reasons: faint (SUVmax close to the expert outline threshold), small (< 0.5 mL),
  next to physiological uptake (organ with high normal tracer activity), diffuse bone (many faint missed bone
  lesions in one patient). These tags are hypotheses, not ground truth.
- MedGemma (``build_messages_review``) sees the expert and model MIPs and the review table and writes the
  SEGMENTATION REVIEW: pattern of misses by organ, probable reasons, and whether the misses matter for eligibility.
- ``check_review`` verifies the IDs, sites and numbers it cites and how often its stated reasons agree with the tags.

The review compares against the expert label, so it is a separate prompt: the v3 report stays blinded to the source.
Units: SUVbw (g/mL), mL, mm.
"""
from __future__ import annotations

import base64  # MIP PNG -> prompt payload
import json  # strict JSON for the prompt
import re  # ID / section / reason parsing

from petct.check import _compatible, _is_rounding_of, extract_numbers
from petct.report_v2 import ORGAN_GROUPS, _f, organ_group, pretty_organ
from petct.runlog import get_logger

log = get_logger(__name__)

REVIEW_VERSION = "1.1"  # 1.1: model-only regions listed with their model-MIP IDs; expert vs model decisions
FAINT_RATIO = 1.5  # SUVmax below 1.5x the expert outline threshold -> "faint" (little contrast over the cut-off)
SMALL_ML = 0.5  # below the measurable-lesion size used by the rules
DIFFUSE_BONE_MIN = 10  # >= this many faint missed bone lesions in one scan -> "diffuse_bone" pattern
MAX_LISTED = 15  # missed lesions listed one by one (largest first); the rest are only counted per organ
# Organ groups (report_v2.ORGAN_GROUPS names) with high physiological uptake, per tracer.
PHYSIO = {"PSMA": {"kidneys", "urinary bladder", "bowel", "stomach", "liver", "spleen"},
          "FDG": {"kidneys", "urinary bladder", "bowel", "stomach", "brain", "heart", "liver"}}
TAGS = ("faint", "small", "next_to_physiological_uptake", "diffuse_bone", "unexplained")
# Words in MedGemma's text that state each reason (used to score agreement with the tags).
REASON_WORDS = {"faint": r"faint|low[\s-]*(uptake|contrast|avidity|intensity)|close to the threshold|weak|subtle",
                "small": r"small|tiny|minute|sub-?centimet",
                "next_to_physiological_uptake": r"physiolog|adjacent|next to|near|excret|urinary|bowel|renal|kidney|bladder",
                "diffuse_bone": r"diffuse|marrow|widespread"}
ORGAN_WORDS = ("liver", "spleen", "kidney", "bladder", "bowel", "colon", "stomach", "lung", "brain", "prostate", "rib",
               "vertebra", "sacrum", "hip", "femur", "humerus", "skull", "sternum", "pelvis", "lymph node")  # site claims
_XID = re.compile(r"\b([PF])(\d+)\b")  # expert lesion IDs, as on the expert MIP


def _group(organ: str) -> str:
    """Organ group name for reporting ('other' for structures outside report_v2.ORGAN_GROUPS)."""
    g = organ_group(organ)
    return g[1] if g else "other"


def tag_lesion(suv_max: float, vol_ml: float, organ: str, region: str, tracer: str, thr: float) -> list[str]:
    """Rule-based probable reasons a single expert lesion was missed (diffuse_bone is added per scan later).

    Args:
        suv_max: lesion SUVmax (SUVbw).  vol_ml: lesion volume (mL).  organ: totseg organ name.
        region: anatomy region ('bone', 'visceral', ...).  tracer: 'PSMA' or 'FDG'.
        thr: expert outline SUV threshold of this scan (SUVbw).
    Returns:
        Subset of TAGS; ['unexplained'] when no rule applies.
    """
    tags = []
    if thr and suv_max < FAINT_RATIO * thr:
        tags.append("faint")  # little contrast above the cut-off used to draw the expert outline
    if vol_ml < SMALL_ML:
        tags.append("small")
    if _group(organ) in PHYSIO[tracer]:
        tags.append("next_to_physiological_uptake")  # inside/at an organ with high normal activity
    return tags or ["unexplained"]


def review_case(pid: str, expert: dict[str, list[dict]], detected: dict[str, set[str]], thr: dict[str, float],
                model: dict[str, dict]) -> dict:
    """Review facts for one patient (both tracers): expert lesions, which were missed, tags and organ summary.

    Args:
        pid: patient id.
        expert: {'PSMA': anatomy_psma expert rows, 'FDG': anatomy_fdg expert rows} (id, organ, region, suv_max or
            fdg_suv_max, vol_ml).
        detected: {tracer: expert IDs the model touched}.
        thr: {tracer: expert outline SUV threshold (SUVbw)}.
        model: {tracer: {'n': model lesions, 'ml': model volume, 'extra_n': model-only lesions, 'extra_ml': mL,
            'extra_organs': [organ groups]}}.
    Returns:
        JSON-serialisable dict {patient, tracers: {tracer: {...}}}.
    """
    out = {"patient": pid, "review_version": REVIEW_VERSION, "tracers": {}}
    for tr in ("PSMA", "FDG"):
        key = "suv_max" if tr == "PSMA" else "fdg_suv_max"
        rows = expert.get(tr, [])
        missed = []
        for r in rows:
            if r["id"] in detected.get(tr, set()):
                continue
            missed.append({"id": r["id"], "site": pretty_organ(r["organ"]), "organ_group": _group(r["organ"]),
                           "region": r["region"], "suv_max": _f(r[key]), "vol_ml": _f(r["vol_ml"], 2),
                           "suv_max_over_threshold": _f(r[key] / thr[tr], 2) if thr.get(tr) else None,
                           "tags": tag_lesion(r[key], r["vol_ml"], r["organ"], r["region"], tr, thr.get(tr, 0.0))})
        faint_bone = [m for m in missed if m["region"] == "bone" and "faint" in m["tags"]]
        if len(faint_bone) >= DIFFUSE_BONE_MIN:
            for m in faint_bone:  # many faint bone lesions together: a diffuse marrow pattern, not isolated spots
                m["tags"] = [t for t in m["tags"] if t != "unexplained"] + ["diffuse_bone"]
        e_ml = sum(r["vol_ml"] for r in rows)
        m_ml = sum(m["vol_ml"] for m in missed)
        by_organ = {}
        for m in missed:
            g = by_organ.setdefault(m["organ_group"], {"organ_group": m["organ_group"], "n": 0, "vol_ml": 0.0,
                                                       "max_suv_max": 0.0, "tags": {}})
            g["n"] += 1; g["vol_ml"] += m["vol_ml"]; g["max_suv_max"] = max(g["max_suv_max"], m["suv_max"] or 0.0)
            for t in m["tags"]:
                g["tags"][t] = g["tags"].get(t, 0) + 1
        organs = sorted(by_organ.values(), key=lambda g: -g["vol_ml"])
        for g in organs:
            g["vol_ml"] = _f(g["vol_ml"], 2); g["max_suv_max"] = _f(g["max_suv_max"])
        tag_ml = {t: _f(sum(m["vol_ml"] for m in missed if t in m["tags"]), 2) for t in TAGS}
        mo = model.get(tr, {})
        out["tracers"][tr] = {
            "expert_threshold_suv": _f(thr.get(tr), 2),
            "expert_n": len(rows), "expert_ml": _f(e_ml), "model_n": mo.get("n", 0), "model_ml": _f(mo.get("ml", 0.0)),
            "model_empty": mo.get("n", 0) == 0,
            "detected_n": len(rows) - len(missed), "missed_n": len(missed), "missed_ml": _f(m_ml),
            "missed_pct_ml": _f(100 * m_ml / e_ml) if e_ml else 0.0,
            "extra_n": mo.get("extra_n", 0), "extra_ml": _f(mo.get("extra_ml", 0.0)), "extra_organs": mo.get("extra_organs", []),
            "model_only_regions": [{"model_id": r["id"], "site": pretty_organ(r["organ"]), "suv_max": _f(r["suv_max"]),
                                    "vol_ml": _f(r["vol_ml"], 2)} for r in mo.get("extra", [])],  # possible false positives
            "missed_ml_by_tag": tag_ml, "missed_by_organ": organs,
            "missed_lesions": sorted(missed, key=lambda m: -m["vol_ml"])[:MAX_LISTED]}
    return out


def template_review(rc: dict) -> str:
    """Deterministic review text from the facts alone (the no-LLM baseline arm)."""
    lines = ["SEGMENTATION REVIEW:"]
    for tr, t in rc["tracers"].items():
        if t["expert_n"] == 0:
            lines.append(f"{tr}: no expert disease."); continue
        head = (f"{tr}: the model found {t['detected_n']} of {t['expert_n']} expert lesions; "
                f"{t['missed_n']} missed ({t['missed_ml']} mL, {t['missed_pct_ml']}% of expert volume).")
        if t["model_empty"]:
            head += " The model output is empty."
        lines.append(head)
        for g in t["missed_by_organ"][:3]:
            top = max(g["tags"], key=g["tags"].get)
            lines.append(f"  {g['organ_group']}: {g['n']} missed ({g['vol_ml']} mL), mostly {top.replace('_', ' ')}.")
        if t["extra_n"]:
            lines.append(f"  {t['extra_n']} model-only regions ({t['extra_ml']} mL).")
    return "\n".join(lines)


SYSTEM_REVIEW = (
    "You are a nuclear medicine physician auditing an automatic lesion segmentation of PSMA and FDG PET against an "
    "expert segmentation, for a research quality report.\n"
    "Images: (1) expert contours on coronal maximum-intensity projections, left PSMA, right FDG; labels P1.. and F1.. "
    "are the expert lesion IDs used in DATA. (2) the automatic model's contours on the same projections; its labels are "
    "its own: write them as 'model P3', 'model F2' (model_id in DATA), never as bare IDs.\n"
    "DATA, per tracer: the SUV threshold the expert used to draw outlines; expert and model lesion counts and volumes; "
    "which expert lesions the model missed, with site, SUVmax, SUVmax divided by the threshold, volume and rule-based "
    "candidate reasons (faint, small, next_to_physiological_uptake, diffuse_bone, unexplained); missed volume by organ; "
    "model-only regions (possible false positives) with their model IDs, site, SUVmax and volume; and the eligibility "
    "decision of each rule computed from the expert and from the model outlines ('indeterminate' = cannot be decided, "
    "e.g. no FDG lesion segmented). The candidate reasons are hypotheses from simple rules: agree or disagree using the "
    "images.\n"
    "Base every statement on the images and DATA. Cite expert lesion IDs and their sites. Numbers must come from DATA.\n"
    "Write one section, 'SEGMENTATION REVIEW:', with for each tracer: (a) how much expert disease was missed and where, "
    "(b) the probable reason for each important miss or group of misses (e.g. faint diffuse marrow disease close to "
    "the outline threshold; disease next to intense physiological urinary, renal or bowel activity; small fragments), "
    "(c) whether the misses look clinically important or are small threshold fragments, (d) model-only regions that "
    "look physiological (e.g. bowel, urinary, salivary activity) or like real disease the expert did not outline; "
    "(e) for every rule whose decision differs between expert and model, which segmentation difference causes it. "
    "End with 'MAIN FAILURE MODE: <one line>'."
)


def build_messages_review(rc: dict, expert_png: str | None, model_png: str | None) -> list[dict]:
    """Chat messages for the review prompt: expert MIP, model MIP, then the review DATA.

    Raises:
        ValueError: non-finite numbers in DATA.
    """
    data = {k: v for k, v in rc.items() if k != "patient"}  # patient ID blinded
    text = f"DATA:\n{json.dumps(data, allow_nan=False, separators=(',', ':'))}\n\nWrite the segmentation review."
    content = [{"type": "image", "image_b64": base64.b64encode(open(p, "rb").read()).decode()} for p in (expert_png, model_png) if p]
    content.append({"type": "text", "text": text})
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM_REVIEW}]}, {"role": "user", "content": content}]


def _allowed(rc: dict) -> list[tuple[float, str]]:
    """Every quotable number in a review case as (value, unit), units from key names."""
    out = []

    def walk(obj, key):
        """Collect finite numbers with a unit guessed from the key."""
        if isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)):
            k = key.lower()
            out.append((float(obj), "pct" if "pct" in k else "suv" if "suv" in k else  # pct first: 'missed_pct_ml' is a %
                        "ml" if k.endswith("_ml") or k == "ml" else "any"))
        elif isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, str(k))
        elif isinstance(obj, list):
            for v in obj:
                walk(v, key)

    walk(rc["tracers"], "")
    return out + [(FAINT_RATIO, "any"), (SMALL_ML, "ml")]


def check_review(text: str, rc: dict) -> dict:
    """Check a MedGemma segmentation review against its facts.

    Checks: unknown expert IDs; ID cited with another lesion's site ('P3 (liver)' when P3 is in the rib); numbers
    that are not a valid rounding of a DATA value with a compatible unit; and, for each missed lesion cited in a
    sentence, whether the reason words in that sentence agree with its rule tags (agreement is reported, not counted
    as an error, since the tags are hypotheses).

    Args:
        text: MedGemma output.  rc: review_case output.
    Returns:
        {"errors": [...], "agreement": {"n_scored", "n_agree", "rate"}, "summary": {...}}.
    """
    les = {m["id"]: m for t in rc["tracers"].values() for m in t["missed_lesions"]}
    known_sites = {m["site"].split(" (")[0].lower() for m in les.values()}
    # any organ word in brackets after an ID is a site claim, even for organs with no missed lesion
    claim_sites = known_sites | {g for _, g, _ in ORGAN_GROUPS} | set(ORGAN_WORDS)
    errors, n_scored, n_agree = [], 0, 0
    stripped = _XID.sub(" ", text)
    for s in sorted(known_sites, key=len, reverse=True):
        stripped = re.sub(re.escape(s), " ", stripped, flags=re.I)  # 'T5 vertebra' is a name, not a number
    stripped = re.sub(r"\b[CTL]\d{1,2}\b", " ", stripped)
    allowed = _allowed(rc)
    for n in extract_numbers(stripped):
        x = n["value"] * 10 if n["unit"] == "cm" else n["value"]
        d = max(n["decimals"] - 1, 0) if n["unit"] == "cm" else n["decimals"]
        if not any(_compatible(n["unit"], u) or u == "any" for v, u in allowed if _is_rounding_of(x, d, v)):
            errors.append({"type": "unsupported_number", "id": None, "sentence": n["text"]})
    expert_ids = {m["id"] for m in les.values()}
    n_expert = {tr: t["expert_n"] for tr, t in rc["tracers"].items()}
    for sent in re.split(r"(?<=[.;])\s+|\n", text):
        ids = [f"{a}{b}" for a, b in _XID.findall(re.sub(r"model\s+[PF]\d+", " ", sent, flags=re.I))]  # model IDs are not expert IDs
        for i in dict.fromkeys(ids):
            tr = "PSMA" if i.startswith("P") else "FDG"
            if int(i[1:]) > n_expert.get(tr, 0):
                errors.append({"type": "unknown_id", "id": i, "sentence": sent})
        for i, phrase in re.findall(r"\b([PF]\d+)\s*\(([^)]{2,60})\)", sent):
            ph = phrase.lower()
            if i in les and any(x in ph for x in claim_sites) and les[i]["site"].split(" (")[0].lower() not in ph:
                errors.append({"type": "wrong_site", "id": i, "sentence": sent})
        cited = [i for i in dict.fromkeys(ids) if i in expert_ids]
        stated = {t for t, rx in REASON_WORDS.items() if re.search(rx, sent, re.I)}
        if len(cited) == 1 and stated:  # one lesion, at least one reason: score agreement with its tags
            n_scored += 1
            n_agree += bool(stated & set(les[cited[0]]["tags"]))
    has_section = bool(re.search(r"SEGMENTATION REVIEW", text, re.I))
    has_mode = bool(re.search(r"MAIN FAILURE MODE\s*:", text, re.I))
    summary = {"n_errors": len(errors), "has_section": has_section, "has_failure_mode": has_mode,
               "faithful": not errors and has_section}
    log.info("check_review: %d errors, %d/%d reason agreements", len(errors), n_agree, n_scored)
    return {"errors": errors, "agreement": {"n_scored": n_scored, "n_agree": n_agree,
                                            "rate": n_agree / n_scored if n_scored else None}, "summary": summary}
