"""TheraTrace-Check: is a generated PET report faithful to its measurement table and rules trace?

Three checks, all deterministic, against the dict from ``petct.report_features.build_report_table``:

1. Numbers. Every number in the report must be a valid rounding of a value in the table (patient block,
   lesion rows, or trace values/thresholds) of a compatible unit. A number that matches nothing is
   "unsupported" (hallucinated, miscomputed or mis-copied).
2. Decisions. The report's ELIGIBILITY section must state, per rule, the same decision as the trace.
3. Reasons. For an ineligible rule, the stated reason must cite at least one failing criterion and must not
   cite a criterion that passed.

The reporter prompt (``petct.reporter``) asks for one line per rule, "<rule>: <eligible|ineligible> — <reason>",
so checks 2-3 parse that section; free-text decisions elsewhere are not scored. Reason matching uses keyword
patterns per criterion (``CRITERION_PATTERNS``) — a lexical check, not a semantic one; stated as a limitation.
"""
from __future__ import annotations

import math  # isfinite for table leaves
import re  # number / unit / section parsing

from petct.runlog import get_logger

log = get_logger(__name__)

RULES = ("TheraP", "VISION", "FDG_screen")  # rule names as they appear in the trace

# A number: optional sign, digits, optional decimals. Lookarounds stop matches inside words such as "Ga68" or "v1.0".
_NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?![\w.]*\d)")
# Units recognised immediately after a number (case-insensitive). Order matters: "g·mL" before "mL".
_UNIT_AFTER = [("tlg", re.compile(r"\s*g\s*[·*x×]?\s*ml\b", re.I)),
               ("ml", re.compile(r"\s*(ml|cc|cm3|cm³)\b", re.I)),
               ("mm", re.compile(r"\s*mm\b", re.I)),
               ("cm", re.compile(r"\s*cm\b", re.I)),
               ("pct", re.compile(r"\s*%")),
               # "21 measurable PSMA lesions", "38 regions": a count even when "SUV" appears just before (E30)
               ("count", re.compile(r"\s*(measurable\s+|psma\s+|fdg\s+|discordant\s+|concordant\s+|unexplained\s+)*"
                                    r"(lesions?|regions?|foci|components?)\b", re.I))]
# Numbers preceded by these words are identifiers or structure, not measurements, and are skipped.
_SKIP_BEFORE = re.compile(r"(lesion|#|no\.|number|site|version|v|section|step|figure|table)\s*$", re.I)
# Numbers glued to an isotope or tracer name ("177Lu", "68Ga", "18F-FDG", "Lu-177") are names, not measurements.
_ISOTOPE_AFTER = re.compile(r"^(\}\$)?-?(lu|ga|f|y|ac)\b", re.I)  # glued only ("3 FDG-avid lesions" stays a count); "$^{177}$Lu" LaTeX (E30)
_ISOTOPE_BEFORE = re.compile(r"(lu|ga|f|y|ac)\s*-\s*$", re.I)
_SUV_CONTEXT = re.compile(r"suv", re.I)  # "SUV" within the preceding window marks an SUV value
_SUV_WINDOW = 30  # characters looked back for "SUV" context

# Reason keywords per trace criterion (matched case-insensitively against the reason clause of one rule line).
CRITERION_PATTERNS = {
    "PSMA SUVmax >= 20": r"\b20\b|twenty|(low|insufficient|inadequate)\s+(psma\s+)?(uptake|expression|avidity)",
    "all measurable lesions SUVmax >= 10": r"\b10\b|\bten\b|(below|under|less than)\s+10",
    "target lesions": r"\b10\b|\bten\b|(below|under|less than)\s+10|target",
    "FDG+/PSMA- disease": r"fdg|discordan|psma[\s-]*neg",
    # must not fire on the VISION liver criterion's own wording "no measurable lesion WITH SUVmax <= liver"
    ">= 1 measurable PSMA lesion": r"no\s+measurable(\s+psma)?\s+lesions?\b(?!\s+with)|at least one measurable|>=\s*1\s+measurable|no\s+psma[\s-]*(avid|positive)",
    "no measurable lesion with SUVmax <= liver SUVmean": r"liver",
}


def _unit_of_key(key: str) -> str:
    """Unit category of a table field from its name: 'suv', 'ml', 'tlg', 'mm' or 'count'."""
    k = key.lower()
    if "tlg" in k:
        return "tlg"  # total lesion glycolysis, g·mL
    if "suv" in k:
        return "suv"  # SUVbw, g/mL
    if k.endswith("_ml") or "ttb" in k:
        return "ml"  # volumes
    if k.endswith("_mm"):
        return "mm"  # distances
    return "count"  # lesion counts and other dimensionless integers


def _unit_of_criterion(criterion: str) -> str:
    """Unit category of a trace criterion's value/threshold from its wording."""
    if "mL" in criterion:
        return "ml"  # FDG+/PSMA- volume
    if "SUV" in criterion and "lesion with" not in criterion and not criterion.startswith(">= 1 "):  # ">= 10" must not match ">= 1"
        return "suv"  # SUVmax thresholds 20 / 10
    return "count"  # lesion counts (>= 1 measurable, n below liver)


def allowed_values(table: dict) -> list[tuple[float, str, str]]:
    """Every numeric value a report may quote, as (value, unit category, source path).

    Args:
        table: dict from build_report_table (keys "patient", "lesions", "trace").
    Returns:
        List of (value, unit, path); non-finite and None leaves are excluded.
    """
    out: list[tuple[float, str, str]] = []

    def walk(obj, path: str, unit_key: str):
        """Recurse through dicts/lists collecting finite numbers; unit taken from the nearest key name."""
        if isinstance(obj, bool):
            return  # bools are ints in Python; pass/fail flags are not quotable numbers
        if isinstance(obj, (int, float)):
            if math.isfinite(obj):
                out.append((float(obj), _unit_of_key(unit_key), path))
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, f"{path}.{k}", str(k))
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, f"{path}[{i}]", unit_key)

    walk(table.get("patient", {}), "patient", "")
    walk(table.get("lesions", []), "lesions", "")
    pattern = table.get("patient", {}).get("disease_pattern", {})
    regions = pattern.get("regions", {}) if isinstance(pattern, dict) else {}
    if isinstance(regions, dict):  # region counts are counts even though nested under keys like "bone"
        out.extend((float(v), "count", f"patient.disease_pattern.regions.{k}") for k, v in regions.items()
                   if isinstance(v, (int, float)) and not isinstance(v, bool))
        out.append((float(sum(v for v in regions.values() if isinstance(v, (int, float)))), "count",
                    "patient.disease_pattern.regions.total"))  # total lesion count is quotable
    out.append((5.0, "count", "patient.disease_pattern.threshold"))  # "oligometastatic (<=5)" wording quotes 5
    for r in table.get("trace", []):
        for c in r.get("criteria", []):
            u = _unit_of_criterion(c["criterion"])
            out.append((float(c["value"]), u, f"trace.{r['rule']}.{c['criterion']}.value"))
            out.append((float(c["threshold"]), u, f"trace.{r['rule']}.{c['criterion']}.threshold"))
    return out


def _decimals(s: str) -> int:
    """Number of decimals written in a numeric string ('38.6' -> 1, '39' -> 0)."""
    return len(s.split(".")[1]) if "." in s else 0


def _is_rounding_of(x: float, d: int, v: float) -> bool:
    """True when x (written with d decimals) is a correct rounding of v: |x - v| <= half a unit of the last digit."""
    return abs(x - v) <= 0.5 * 10 ** (-d) + 1e-9


def _compatible(text_unit: str, table_unit: str) -> bool:
    """Whether a number's unit in the text can match a table value's unit category."""
    if text_unit == "any":
        return True  # no unit and no SUV context: allow any field
    if text_unit == "cm":
        return table_unit == "mm"  # cm compared after x10 conversion
    if text_unit == "count":
        return table_unit in ("count", "any")  # lesion/region counts: count fields or unit-less table numbers
    return text_unit == table_unit


def extract_numbers(text: str) -> list[dict]:
    """Find quoted measurements in report text.

    Args:
        text: report text.
    Returns:
        List of {"text", "value", "decimals", "unit", "start"}; unit is 'ml', 'tlg', 'mm', 'cm', 'pct',
        'suv' (no unit but "SUV" within 30 characters before) or 'any'. Identifier numbers
        ("lesion 3", "#2", "version 1.0") are skipped.
    """
    found = []
    for m in _NUM.finditer(text):
        before = text[max(0, m.start() - 12):m.start()]
        if _SKIP_BEFORE.search(before):
            continue  # identifier, not a measurement
        after = text[m.end():m.end() + 40]  # long enough for "21 measurable PSMA lesions" (E30)
        if _ISOTOPE_AFTER.match(after) or _ISOTOPE_BEFORE.search(text[max(0, m.start() - 4):m.start()]):
            continue  # radionuclide mass number, e.g. 177Lu-PSMA
        unit = next((u for u, rx in _UNIT_AFTER if rx.match(after)), None)
        if unit is None:
            unit = "suv" if _SUV_CONTEXT.search(text[max(0, m.start() - _SUV_WINDOW):m.start()]) else "any"
        found.append({"text": m.group(), "value": float(m.group()), "decimals": _decimals(m.group().lstrip("+-")),
                      "unit": unit, "start": m.start()})
    return found


def check_numbers(text: str, table: dict) -> list[dict]:
    """Match every quoted number against the table.

    Args:
        text: report text.
        table: build_report_table output.
    Returns:
        One dict per number: extract_numbers fields plus "supported" (bool) and "source" (table path or None).
    """
    allowed = allowed_values(table)
    out = []
    for n in extract_numbers(text):
        x = n["value"] * 10 if n["unit"] == "cm" else n["value"]  # cm -> mm before comparing
        d = max(n["decimals"] - 1, 0) if n["unit"] == "cm" else n["decimals"]  # 1.2 cm == 12 mm precision
        src = next((p for v, u, p in allowed if _compatible(n["unit"], u) and _is_rounding_of(x, d, v)), None)
        out.append({**n, "supported": src is not None, "source": src})
    return out


def parse_eligibility(text: str) -> dict[str, dict]:
    """Parse the ELIGIBILITY lines "<rule>: <eligible|ineligible> — <reason>".

    Args:
        text: report text.
    Returns:
        {rule: {"decision": "eligible"|"ineligible", "reason": str}} for each rule line found;
        "not eligible" counts as ineligible. Rules with no line are absent.
    """
    out = {}
    for rule in RULES:
        name = rule.replace("_", r"[\s_-]?")  # FDG_screen also matches "FDG screen" / "FDG-screen"
        m = re.search(rf"(?:^|eligibility:)[^\w\n]*{name}\W*[:\-–—]\s*(.*)$", text, re.I | re.M)
        if not m:
            continue
        line = m.group(1)
        dm = re.search(r"\b(not\s+eligible|ineligible|indeterminate|eligible)\b", line, re.I)
        if not dm:
            continue  # line present but no decision word
        g = dm.group(1).lower()
        dec = g if g in ("eligible", "indeterminate") else "ineligible"  # 'not eligible' -> ineligible
        out[rule] = {"decision": dec, "reason": line[dm.end():].strip(" -–—:;,.")}
    return out


def _criterion_cited(criterion: str, reason: str) -> bool:
    """Whether the reason clause cites this criterion (keyword match, see CRITERION_PATTERNS)."""
    key = next((k for k in CRITERION_PATTERNS if criterion.startswith(k)), None)
    if key is None:
        log.warning("no reason pattern for criterion %r", criterion)
        return False
    return re.search(CRITERION_PATTERNS[key], reason, re.I) is not None


def check_decisions(text: str, table: dict) -> list[dict]:
    """Compare stated decisions and reasons with the trace.

    Args:
        text: report text.
        table: build_report_table output (uses "trace").
    Returns:
        One dict per rule: rule, truth, stated (None if omitted), decision_ok, and for ineligible rules
        reason_ok (cites >= 1 failing criterion) and spurious (passing criteria cited).
    """
    stated = parse_eligibility(text)
    out = []
    for r in table["trace"]:
        s = stated.get(r["rule"])
        row = {"rule": r["rule"], "truth": r["decision"], "stated": s["decision"] if s else None}
        row["decision_ok"] = s is not None and s["decision"] == r["decision"]
        if r["decision"] == "ineligible":
            reason = s["reason"] if s else ""
            failing = [c["criterion"] for c in r["criteria"] if c["pass"] is not True]  # failed or not assessable
            passing = [c["criterion"] for c in r["criteria"] if c["pass"]]
            row["reason_ok"] = any(_criterion_cited(c, reason) for c in failing)
            row["spurious"] = [c for c in passing if _criterion_cited(c, reason)]
        out.append(row)
    return out


def check_report(text: str, table: dict) -> dict:
    """Run all TheraTrace-Check checks on one report.

    Args:
        text: generated report.
        table: the build_report_table dict the report was generated from.
    Returns:
        {"numbers": [...], "decisions": [...], "summary": {n_numbers, n_unsupported, number_precision,
        decision_accuracy, reason_accuracy, n_spurious, faithful}}. number_precision is NaN when the report
        quotes no numbers; reason_accuracy is NaN when no rule is ineligible. faithful = no unsupported number,
        every decision correct, every ineligible reason correct, no spurious reason.
    """
    nums = check_numbers(text, table)
    decs = check_decisions(text, table)
    n_bad = sum(not n["supported"] for n in nums)
    reasons = [d["reason_ok"] for d in decs if "reason_ok" in d]
    n_spur = sum(len(d.get("spurious", [])) for d in decs)
    summary = {"n_numbers": len(nums), "n_unsupported": n_bad,
               "number_precision": (len(nums) - n_bad) / len(nums) if nums else float("nan"),
               "decision_accuracy": sum(d["decision_ok"] for d in decs) / len(decs) if decs else float("nan"),
               "reason_accuracy": sum(reasons) / len(reasons) if reasons else float("nan"),
               "n_spurious": n_spur}
    summary["faithful"] = (n_bad == 0 and all(d["decision_ok"] for d in decs) and all(reasons) and n_spur == 0)
    log.info("check_report: %d numbers (%d unsupported), decisions %s, faithful=%s",
             len(nums), n_bad, [d["decision_ok"] for d in decs], summary["faithful"])
    return {"numbers": nums, "decisions": decs, "summary": summary}


# ---------------------------------------------------------------------------------------------------------------
# v2: anatomy text written by MedGemma (no numbers allowed; claims about lesion IDs checked against the case)
# ---------------------------------------------------------------------------------------------------------------
_ID = re.compile(r"\b([PF])(\d+)\b")  # lesion IDs as printed on the MIP
_DISC_WORDS = re.compile(r"fdg\s*\+\s*/\s*psma\s*-|discordan|outside\s+(the\s+)?psma|psma[\s-]*negative|mismatch", re.I)
_CONC_WORDS = re.compile(r"\bconcordan|matched|psma[\s-]*positive|corresponding psma", re.I)
# negated correspondence ("without corresponding PSMA uptake", "no PSMA-avid counterpart") is a DISCORDANT claim;
# these spans are removed before the concordant search so "corresponding psma" inside them is not read as concordant (E31)
_NEG_CORR = re.compile(r"\b(not\s+clearly\s+associated\s+with\s+the|without|no|not|lack\w*|absen\w*|minimal(\s+to\s+no)?|do(es)?\s+not\s+(show|have))\s+"
                       r"(\w+[\s-]+){0,3}(corresponding|matching|psma)[\w\s-]{0,30}?(psma|counterpart|uptake)", re.I)
# size statements ("below the 10 mm long-axis threshold") are not uptake claims (E31)
_CONTRAST = re.compile(r"\bwhile\b|\bwhereas\b|\bbut\b|\bhowever\b|;", re.I)  # clause boundaries for status claims (E31)
_SIZE_WORDS = re.compile(r"\d+(\.\d+)?\s*(mm|cm)\b|long[\s-]*axis|short[\s-]*axis|\bsize\b|measurab", re.I)
_BELOW_WORDS = re.compile(r"below|low[\s-]*(uptake|avid)|fails?\b|not\s+meet|insufficient", re.I)
_PROBLEM_WORDS = re.compile(r"not\s+match|does\s+not\s+(correspond|match)|mismatch|artefact|artifact|spurious|"
                            r"questionable|doubtful|unclear|misregist|misalign", re.I)
# "site (P1, P2)" -> the IDs in brackets belong to the site phrase right before them
_PAIR = re.compile(r"([A-Za-z][A-Za-z0-9 ]{1,40}?)\s*\(\s*((?:[PF]\d+\s*,?\s*(?:and\s+)?)+)\)")
_PAIR_REV = re.compile(r"\b([PF]\d+)\s*\(([^)]{2,60})\)")  # "P2 (T5 vertebra)" -> ID then its site in brackets
# rule -> (failing criterion prefix, lesion flag that explains it)
_LOCATION_EVIDENCE = {"PSMA SUVmax >= 20": None, "all measurable lesions SUVmax >= 10": ("P", "below_suvmax_10"),
                      "target lesions": ("P", "target_below_10"),
                      "FDG+/PSMA- disease": ("F", "discordant"), ">= 1 measurable PSMA lesion": None,
                      "no measurable lesion with SUVmax <= liver SUVmean": ("P", "at_or_below_liver")}
_PHYSIO_WORDS = re.compile(r"physiolog|excret|normal\s+(uptake|activity)|urinary|bladder|bowel|gut|kidney|renal|"
                           r"salivary|ureter|not\s+(true\s+)?disease|false\s+positive", re.I)


def _sections(text: str) -> dict[str, str]:
    """Split v2 output into ANATOMY / CRITERIA / DATA ISSUES (missing sections -> '')."""
    out, cur = {"ANATOMY": "", "CRITERIA": "", "DATA ISSUES": ""}, None
    for line in text.splitlines():
        m = re.match(r"\W*(ANATOMY|CRITERIA|ELIGIBILITY|DATA ISSUES|PSMA FINDINGS|FDG FINDINGS|FINDINGS|CONCORDANCE|IMPRESSION)"
                     r"\W*:?\s*(.*)$", line, re.I)
        if m:
            cur = m.group(1).upper(); line = m.group(2)
            cur = {"ELIGIBILITY": "CRITERIA", "PSMA FINDINGS": "ANATOMY", "FDG FINDINGS": "ANATOMY",
                   "CONCORDANCE": "ANATOMY", "IMPRESSION": "ANATOMY", "FINDINGS": "ANATOMY"}.get(cur, cur)  # v3 headers -> v2 roles
        if cur:
            out[cur] += line + "\n"
    return out


def _sentences(text: str) -> list[str]:
    """Rough sentence split on '.', ';' and newlines (sufficient for claim localisation)."""
    return [s for s in re.split(r"(?<=[.;])\s+|\n", text) if s.strip()]


def allowed_values_case(case: dict) -> list[tuple[float, str, str]]:
    """Every quotable number in a v2/v3 case as (value, unit, path); units from key names as in allowed_values."""
    out: list[tuple[float, str, str]] = []

    def walk(obj, path, key):
        """Collect finite numbers; trace criteria get their unit from the criterion wording."""
        if isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)):
            if math.isfinite(obj):
                k = key.lower()
                unit = ("suv" if "suv" in k else "ml" if k.endswith("_ml") or "_ml_" in k else
                        "count" if k in ("organ_dice", "n_measurable", "n_lesions_below_liver") else _unit_of_key(k))
                out.append((float(obj), unit, path))
            return
        if isinstance(obj, dict):
            if "criterion" in obj:  # trace criterion: value and threshold share the criterion's unit
                u = _unit_of_criterion(obj["criterion"])
                out.extend((float(obj[f]), u, f"{path}.{f}") for f in ("value", "threshold"))
                return
            for k, v in obj.items():
                walk(v, f"{path}.{k}", str(k))
        elif isinstance(obj, list):
            for i, v in enumerate(obj):
                walk(v, f"{path}[{i}]", key)

    walk({k: v for k, v in case.items() if k not in ("mip_png", "fused_png")}, "case", "")
    out += [(float(len(case.get("psma_lesions", []))), "count", "n_psma_lesions"),
            (float(len(case.get("fdg_lesions", []))), "count", "n_fdg_lesions"),
            (float(sum(f.get("status") == "concordant" for f in case.get("fdg_lesions", []))), "count", "n_fdg_concordant"),
            (float(sum(f.get("status") == "discordant" for f in case.get("fdg_lesions", []))), "count", "n_fdg_discordant"),
            (0.5, "ml", "measurable_cutoff"), (5.0, "count", "oligometastatic_cutoff")]
    out += [(float(c), "ml", "sensitivity_cut") for c in (0.5, 1.0, 5.0)] + [(float(m), "mm", "margin") for m in (5, 10, 15)]
    return out


def check_anatomy(text: str, case: dict, fp_ids: set[str] | None = None, numbers: str = "forbid") -> dict:
    """Check MedGemma's v2 anatomy text against the case.

    Checks (claims are only scored in sentences naming exactly one lesion ID, to avoid attributing a word to the
    wrong lesion): unknown IDs; site of the ID (wrong when the sentence names another lesion's site but not its own);
    FDG status words vs concordant/discordant; 'below'-type words on a PSMA lesion that meets the criteria;
    any number written at all; decisions on the CRITERIA lines; and, when fp_ids (model-only regions, from the
    anatomy pass in_expert flag) is given, precision/recall of the IDs called physiological in DATA ISSUES.

    Args:
        text: MedGemma output.  case: report_v2.build_case(_v3) output.  fp_ids: IDs whose region has no expert overlap.
        numbers: "forbid" (prompt v2: any number is an error) or "check" (prompt v3: numbers must match the case).
    Returns:
        {"errors": [{"type", "id", "sentence"}], "decisions": [...], "physio": {...} | None, "summary": {...}}.
    """
    les = {l["id"]: l for l in case["psma_lesions"] + case["fdg_lesions"]}
    sites = {l["site"].split(" (")[0].lower() for l in les.values()}  # 'soft tissue (...)' -> 'soft tissue'
    errors = []
    stripped = _ID.sub(" ", text)  # IDs are not numbers
    for s in sorted(sites, key=len, reverse=True):
        stripped = re.sub(re.escape(s), " ", stripped, flags=re.I)  # 'T5 vertebra', 'right rib 4' are names
    stripped = re.sub(r"\b[CTL]\d{1,2}\b", " ", stripped)  # vertebral levels written without 'vertebra'
    if numbers == "forbid":  # v2: the model must not write numbers at all
        errors += [{"type": "number_in_text", "id": None, "sentence": n["text"]} for n in extract_numbers(stripped)]
    else:  # v3: numbers allowed, but each must be a valid rounding of a case value with a compatible unit
        allowed = allowed_values_case(case)
        for n in extract_numbers(stripped):
            x = n["value"] * 10 if n["unit"] == "cm" else n["value"]
            d = max(n["decimals"] - 1, 0) if n["unit"] == "cm" else n["decimals"]
            if not any(_compatible(n["unit"], u) and _is_rounding_of(x, d, v) for v, u, _ in allowed):
                errors.append({"type": "unsupported_number", "id": None, "sentence": n["text"] + (f" {n['unit']}" if n["unit"] != "any" else "")})
    secs = _sections(text)
    for sent in _sentences(text):
        ids = [f"{a}{b}" for a, b in _ID.findall(sent)]
        errors += [{"type": "unknown_id", "id": i, "sentence": sent} for i in dict.fromkeys(ids) if i not in les]
        # site claims: every "site (IDs)" pair, so list sentences are checked too
        for phrase, idlist in _PAIR.findall(sent):
            ph = phrase.lower()
            named = [x for x in sites if x in ph]  # known site names inside the phrase
            for i in re.findall(r"[PF]\d+", idlist):
                if i in les and named and les[i]["site"].split(" (")[0].lower() not in ph:
                    errors.append({"type": "wrong_site", "id": i, "sentence": sent})
        for i, phrase in _PAIR_REV.findall(sent):
            ph = phrase.lower()
            if i in les and any(x in ph for x in sites) and les[i]["site"].split(" (")[0].lower() not in ph:
                errors.append({"type": "wrong_site", "id": i, "sentence": sent})
        # FDG status claims apply to every F ID in a sentence carrying exactly one kind of status word
        for cl in _CONTRAST.split(sent):  # "blue (F1) match, while red (F4) are PSMA-negative": score each clause (E31)
            neg = bool(_NEG_CORR.search(cl))  # negated correspondence counts as a discordant claim
            disc_w, conc_w = bool(_DISC_WORDS.search(cl)) or neg, bool(_CONC_WORDS.search(_NEG_CORR.sub(" ", cl)))
            if disc_w != conc_w and sent not in secs["DATA ISSUES"]:  # exactly one kind of status word in the clause
                want = "discordant" if disc_w else "concordant"
                errors += [{"type": "wrong_status", "id": i, "sentence": sent} for i in dict.fromkeys(f"{a}{b}" for a, b in _ID.findall(cl)) if i.startswith("F") and i in les and les[i]["status"] != want]
        known = [i for i in dict.fromkeys(ids) if i in les]
        if len(known) == 1 and known[0].startswith("P") and _BELOW_WORDS.search(sent) and not _SIZE_WORDS.search(sent) \
                and not (les[known[0]]["below_suvmax_10"] or les[known[0]]["at_or_below_liver"]) and sent not in secs["DATA ISSUES"]:
            errors.append({"type": "wrong_status", "id": known[0], "sentence": sent})
    # completeness: an ineligible rule's explanation should cite at least one lesion that explains the failure
    crit = secs["CRITERIA"] or text  # v3.2 free-form: rule lines may sit anywhere, without an ELIGIBILITY header
    stated = parse_eligibility(crit)
    unlocated = []
    for r in case["trace"]:
        if r["decision"] != "ineligible":
            continue
        ev = set()
        for c in r["criteria"]:
            key = next((k for k in _LOCATION_EVIDENCE if c["criterion"].startswith(k)), None)
            if c["pass"] or not key or not _LOCATION_EVIDENCE[key]:
                continue
            kind, flag = _LOCATION_EVIDENCE[key]
            ev |= {l["id"] for l in les.values() if l["id"].startswith(kind) and
                   (l.get(flag) is True or l.get("status") == flag or
                    (flag == "target_below_10" and l.get("therap_target") and (l.get("suv_max") or 99.0) < 10))}
        cited = {f"{a}{b}" for a, b in _ID.findall(stated.get(r["rule"], {}).get("reason", ""))}
        if ev and not cited & ev:
            unlocated.append(r["rule"])  # explanation names no lesion that actually fails the criterion
    # contour/physiology flags raised in DATA ISSUES, scored against model-only regions (fp_ids)
    flagged = {f"{a}{b}" for sent in _sentences(secs["DATA ISSUES"])
               if _PHYSIO_WORDS.search(sent) or _PROBLEM_WORDS.search(sent) for a, b in _ID.findall(sent)}
    decs = check_decisions(crit, {"trace": case["trace"]})
    physio = None
    if fp_ids is not None:
        called = flagged
        tp = len(called & fp_ids)
        physio = {"called": sorted(called), "true_fp": sorted(fp_ids), "tp": tp,
                  "false_alarms": sorted(called - fp_ids), "precision": tp / len(called) if called else float("nan"),
                  "recall": tp / len(fp_ids) if fp_ids else float("nan")}
    summary = {"n_errors": len(errors), "decision_accuracy": sum(d["decision_ok"] for d in decs) / len(decs) if decs else float("nan"),  # no rules -> undefined
               "sections_present": all(v.strip() for v in secs.values()), "unlocated_rules": unlocated,
               "n_flagged": len(flagged), "n_false_alarms": len(flagged - fp_ids) if fp_ids is not None else None}
    summary["faithful"] = summary["n_errors"] == 0 and summary["decision_accuracy"] == 1.0
    log.info("check_anatomy: %d errors, decisions %.2f", len(errors), summary["decision_accuracy"])
    return {"errors": errors, "decisions": decs, "physio": physio, "summary": summary}
