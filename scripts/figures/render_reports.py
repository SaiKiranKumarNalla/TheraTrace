"""Render ONE report document per patient, laid out like a clinical report (local HTML, self-contained).

Layout (user decision 2026-12-08, revised: the chain runs first, the expert comparison comes after):
  A. Automated pipeline, no expert input: model outlines + QC flags, eligibility from the model, MedGemma (blind) report.
  B. Comparison with the expert, as the study's questions: Q1 wrong decisions (segmentation, eligibility),
  Q2 is the AI physician's report correct, Q3 did the AI physician ask for a human check when the pipeline was wrong.
  C. Earlier per-outline reports and data tables (folded).
Previous layout, kept below for the section helpers:
  Header   patient ID, examination, indication, rules version, registration quality.
  1. Segmentation review: model vs expert. Lesion counts per tracer, expert vs model MIPs side by side (small),
     MedGemma's review text and its check; missed-lesion table folded.
  2. Eligibility. What each rule requires, then ONE table: every criterion x (expert, model as is, harmonised,
     harmonised without extra regions), value and met/not met, decision row per rule; disagreements highlighted.
  3. MedGemma report (expert masks), PET/CT fusion images, check result; the reports on model masks and all
     lesion / organ tables are folded (hidden by default).
  Footer   VeriTomiX logo.
Usage: .venv/bin/python scripts/figures/render_reports.py [--reports FILE ...] [--only train_0001]
Inputs: drive_sync/cases/cases_v3.jsonl, review_cases.jsonl, fp_ids.json, optional report JSONLs (any prompt version;
  rows with source "review" are segmentation reviews; later files override earlier ones).
Output: drive_sync/reports_html/<patient>.html (contains derived imaging -> stays local, not in git).
"""
import argparse, base64, datetime, html, json, os, sys
from collections import defaultdict
sys.path.insert(0, "src")
from petct.pipeline_qc import qc_as_shown  # QC numbers each report was given (Q2 check)
from petct.check import check_anatomy  # noqa: E402
from petct.seg_review import check_review  # noqa: E402

SOURCES = ("expert", "raw", "harm", "harm_nx")
SHORT = {"expert": "Expert", "raw": "Model (as is)", "harm": "Model (harmonised)", "harm_nx": "Model (harmonised, extras removed)"}
LOGO = "docs/assets/veritomix_logo.png"
# What each rule requires (shown above the table; wording matches petct.eligibility 2.0).
RULE_TEXT = {
    "TheraP": "PSMA SUVmax ≥ 20 · up to 5 target lesions (long axis ≥ 10 mm), each SUVmax ≥ 10 · FDG+/PSMA− disease < 1 mL",
    "VISION": "≥ 1 measurable PSMA lesion (≥ 0.5 mL) · no measurable lesion with SUVmax ≤ liver SUVmean",
    "FDG_screen": "FDG+/PSMA− disease < 1 mL (FDG lesion volume outside PSMA disease widened by 10 mm)",
}
CSS = """body{font-family:-apple-system,Helvetica,Arial,sans-serif;max-width:980px;margin:24px auto;color:#1d2433;font-size:13px;line-height:1.45}
.head{border:1px solid #cfd6e4;border-radius:6px;padding:12px 16px;margin-bottom:18px}
.head h1{font-size:20px;margin:0 0 8px}.head table td{border:none;padding:2px 14px 2px 0}.head table{width:auto}
h2{font-size:16px;color:#0b3a75;border-bottom:2px solid #0b3a75;padding-bottom:3px;margin-top:30px}
h3{font-size:13.5px;margin:16px 0 4px}table{border-collapse:collapse;width:100%;margin:6px 0}
td,th{border:1px solid #dde2ea;padding:3px 7px;text-align:left;vertical-align:top}th{background:#f2f5f9}
.no{color:#b00020;font-weight:600}.yes{color:#0a7a35;font-weight:600}.warn{background:#fff3df}
.mg{background:#f5f8fd;padding:12px 14px;white-space:pre-wrap;border-left:3px solid #2a6fd6;font-family:Georgia,serif;font-size:13.5px}
.muted{color:#6b7380;font-size:12px}.pair{display:flex;gap:10px}.pair figure{flex:1;margin:0}
.pair img{width:100%;max-height:330px;object-fit:contain;border:1px solid #e3e7ee}figcaption{font-size:12px;color:#555;text-align:center}
details{margin:8px 0;border:1px solid #e3e7ee;border-radius:4px;padding:4px 8px}summary{cursor:pointer;font-weight:600;color:#0b3a75}
details img{max-width:100%}.foot{margin-top:40px;border-top:1px solid #dde2ea;padding-top:12px;text-align:center}
.foot img{height:46px}"""
# Plain-language definitions shown under the header; {thr} is filled per patient. Label method: DEEP-PSMA dataset page and
# Zenodo record 18150034 (via search, 2026-12-08); PSMA 3.0 and FDG 1.96-6.02 confirmed from threshold.json (discordance.csv).
# (user request 2026-12-08: the report must explain every term).
GUIDE = """<details open><summary>How to read this report</summary><table>
<tr><td><b>Expert outlines</b></td><td>Reference lesions from the DEEP-PSMA dataset (Peter MacCallum Cancer Centre). Semi-automatic:
first every voxel above an SUV cut-off is selected (PSMA: fixed SUV 3; FDG: liver-based, mean liver SUV + 2 SD, so it differs
per patient, about 2 to 6), then a nuclear medicine physician removes the physiological uptake (kidneys, bladder, salivary
glands, bowel...) by hand. Disease below the cut-off is not included, and disease edges sit exactly at the cut-off, so expert
outlines reach the edge of faint uptake. This scan's cut-offs: {thr}.</td></tr>
<tr><td><b>Model (as is)</b></td><td>Lesions found by the AI model (LesionTracer, autoPET III winner), applied without retraining.
It was trained on autoPET, where tumours were outlined by hand, so its outlines are tighter and follow no SUV cut-off.</td></tr>
<tr><td><b>Model (harmonised)</b></td><td>The model's lesions redrawn with the expert's rule: each lesion widened by 7 mm, then only
voxels at or above this scan's SUV threshold kept. Removes the difference in drawing convention so the comparison is fair.
It cannot add lesions the model never found.</td></tr>
<tr><td><b>Model (harmonised, extras removed)</b></td><td>Harmonised, then every model region touching no expert lesion deleted.
Uses the expert answer, so it is not possible on a real patient: it only shows how much false detections change the decisions.</td></tr>
<tr><td><b>Found / missed / model-only</b></td><td>An expert lesion is found if any model lesion touches it, otherwise missed.
A model region touching no expert lesion is model-only (possible false positive, often physiological uptake).</td></tr>
<tr><td><b>FDG+/PSMA−</b></td><td>FDG-avid disease without PSMA uptake (outside PSMA disease widened by 10 mm). Such disease
would not be treated by 177Lu-PSMA; trials excluded patients with it.</td></tr>
<tr><td><b>MedGemma</b></td><td>Google's medical vision-language model (MedGemma 2, 26B), used zero-shot. It writes the text;
all numbers and decisions are computed by code. TheraTrace-Check checks the lesion IDs, sites, numbers and decisions it states;
statements that something is absent are not yet checked, so read those critically.</td></tr>
</table></details>"""
VARIANT_TEXT = {"V0": "nobody (no check)", "V1": "cannot-assess rule", "V2": "+ no lesions found",
                "V3a": "+ unexplained uptake, all organs (QC 1.0)", "V3": "+ unexplained uptake, disease sites (QC 1.1)",
                "V4": "AI physician (MedGemma, full report run)",
                "M1": "AI physician alone: images only", "M2": "AI physician alone: images + numbers",
                "M3": "AI physician alone: images + numbers + QC result", "V3+M3": "QC rule OR AI physician (images + numbers + QC)"}
ARM_TEXT = {"M1": "images only", "M2": "images + numbers", "M3": "images + numbers + QC result"}  # Q3 decision arms (prompt 4.1)
PIPE: dict[str, dict] = {}  # patient -> pipeline row (qc + model case), drive_sync/cases/pipeline.jsonl
EVAL: dict[str, dict] = {}  # patient -> docs/eval_qc.csv row (expert comparison of the pipeline)
THR: dict[str, dict] = {}  # patient -> {tracer: expert SUV cut-off}, from the review cases
REVIEWS: dict[str, dict] = {}  # patient -> harmonised-model review case (filled in __main__)
REVIEWS_RAW: dict[str, dict] = {}  # patient -> raw-model review case (counts and MIP only; no MedGemma review)


def esc(x) -> str:
    """HTML-escape any value (None -> empty)."""
    return html.escape("" if x is None else str(x))


def img(path: str | None) -> str:
    """Inline a PNG as a data URI so the document is self-contained."""
    if not path or not os.path.exists(path):
        return "<p class='muted'>image not available</p>"
    return f"<img src='data:image/png;base64,{base64.b64encode(open(path, 'rb').read()).decode()}'>"


def figs(items: list[tuple[str, str | None]]) -> str:
    """Captioned images side by side, each given as (caption, path)."""
    return "<div class='pair'>" + "".join(f"<figure>{img(p)}<figcaption>{esc(c)}</figcaption></figure>" for c, p in items) + "</div>"


def pair(a: tuple[str, str | None], b: tuple[str, str | None]) -> str:
    """Two captioned images side by side."""
    return figs([a, b])


def table(rows: list[dict], cols: list[str], warn=lambda r: False, raw: frozenset = frozenset()) -> str:
    """HTML table of dict rows; warn(row) highlights a row; columns in raw hold trusted markup and are not escaped."""
    if not rows:
        return "<p class='muted'>none</p>"
    cell = lambda c, v: v if c in raw else esc(", ".join(map(str, v)) if isinstance(v, list) else v)
    head = "".join(f"<th>{esc(c)}</th>" for c in cols)
    body = "".join(f"<tr class='{'warn' if warn(r) else ''}'>" + "".join(f"<td>{cell(c, r.get(c))}</td>" for c in cols)
                   + "</tr>" for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def fold(title: str, inner: str) -> str:
    """Collapsed block, hidden by default."""
    return f"<details><summary>{esc(title)}</summary>{inner}</details>"


def check(case: dict, report: dict | None, fp_ids: set[str]) -> dict | None:
    """TheraTrace-Check for a report (prompts 3.x and 4.x: numbers checked; older prompts: numbers forbidden)."""
    if not report:
        return None
    mode = "check" if str(report.get("prompt_version", "")).startswith(("3", "4")) else "forbid"  # 3.x and 4.x allow numbers from DATA
    return check_anatomy(report["report"], case, fp_ids, numbers=mode)


def verdict(n_errors: int) -> str:
    """Green 'no errors found' or red error count."""
    return "<span class='yes'>no errors found</span>" if n_errors == 0 else f"<span class='no'>{n_errors} error(s)</span>"


def check_line(chk: dict) -> str:
    """One-line verdict of a report check, with the error list folded."""
    s = chk["summary"]
    out = f"<p class='muted'>TheraTrace-Check: {verdict(s['n_errors'])} · decisions restated correctly {s['decision_accuracy']:.0%}</p>"
    return out + (fold("Errors", table(chk["errors"], ["type", "id", "sentence"])) if chk["errors"] else "")


def header(pid: str, c: dict) -> str:
    """Report header block, as on a clinical report."""
    reg = c["registration"]
    rows = [("Patient ID", f"<b>{esc(pid)}</b>"), ("Examination", "PSMA PET/CT and FDG PET/CT (DEEP-PSMA cohort)"),
            ("Indication", "Assessment for 177Lu-PSMA radioligand therapy, metastatic castration-resistant prostate cancer"),
            ("Eligibility rules", f"TheraP, VISION, FDG screen · rules v{esc(c['trace'][0]['version'])}"),
            ("PSMA↔FDG registration", f"organ Dice {esc(reg['organ_dice'])} ({esc(reg['flag'])})"),
            ("Document generated", datetime.date.today().isoformat())]
    return ("<div class='head'><h1>PSMA / FDG PET/CT — eligibility report</h1><table>" +
            "".join(f"<tr><td class='muted'>{k}</td><td>{v}</td></tr>" for k, v in rows) +
            "</table><p class='muted'>Research output, not for clinical use.</p></div>"
            + GUIDE.replace("{thr}", f"PSMA SUV {THR.get(pid, {}).get('PSMA', '?')}, FDG SUV {THR.get(pid, {}).get('FDG', '?')}"))


def seg_review(pid: str, report: dict | None) -> list[str]:
    """Section 1: model vs expert segmentation (counts, MIPs side by side, MedGemma review, folded missed lesions)."""
    rc = REVIEWS.get(pid)
    out = ["<h2>Q1a. Segmentation: model vs expert</h2>"]
    if rc is None:
        return out + ["<p class='muted'>no review case</p>"]
    both = [("Model (as is)", REVIEWS_RAW.get(pid)), ("Model (harmonised)", rc)]
    rows = [{"tracer": tr, "outlines": name, "expert lesions": t["expert_n"], "expert mL": t["expert_ml"], "model lesions": t["model_n"],
             "found": t["detected_n"], "missed": t["missed_n"], "missed mL (% of expert)": f"{t['missed_ml']} ({t['missed_pct_ml']}%)",
             "model-only regions": f"{t['extra_n']} ({t['extra_ml']} mL)", "_bad": (t["missed_pct_ml"] or 0) > 25}
            for tr in ("PSMA", "FDG") for name, r in both if r for t in [r["tracers"][tr]]]
    out += [table(rows, [k for k in rows[0] if k != "_bad"], lambda r: r["_bad"]),
            figs([("Expert contours", f"drive_sync/mips/{pid}_expert.png"), ("Model as is", f"drive_sync/mips/{pid}_raw.png"),
                  ("Model harmonised", f"drive_sync/mips/{pid}_harm.png")]),
            "<h3>Audit review (MedGemma, sees the expert outlines; not part of the pipeline)</h3>"]
    if report is None:
        out.append("<p class='muted'>not generated yet</p>")
    else:
        n = check_review(report["report"], rc)["summary"]["n_errors"]
        out += [f"<div class='mg'>{esc(report['report'])}</div>", f"<p class='muted'>Review check: {verdict(n)}</p>"]
    missed = [dict(m, tracer=tr, tags=", ".join(m["tags"])) for tr, t in rc["tracers"].items() for m in t["missed_lesions"]]
    out.append(fold(f"Largest missed lesions ({len(missed)})",
                    table(missed, ["tracer", "id", "site", "suv_max", "suv_max_over_threshold", "vol_ml", "tags"])))
    return out


def eligibility(cases: dict) -> list[str]:
    """Section 2: rule definitions, then one table of every criterion across all mask sources."""
    srcs = [s for s in SOURCES if s in cases]
    cols = ["criterion"] + [SHORT[s] for s in srcs]
    out = ["<h2>Q1b. Eligibility: did the pipeline decide as the expert would?</h2>",
           table([{"rule": r, "requires": t} for r, t in RULE_TEXT.items()], ["rule", "requires"]),
           "<p class='muted'>Main setting: 1 mL FDG+/PSMA− cut-off, 10 mm registration margin. Each column is computed "
           "from one set of lesion outlines. Highlighted rows: the outlines disagree.</p>"]
    rows = []
    for k, r in enumerate(cases[srcs[0]]["trace"]):
        dec = {s: cases[s]["trace"][k]["decision"] for s in srcs}
        rows.append({"criterion": f"<b>{esc(r['rule'])}</b>", "_diff": len(set(dec.values())) > 1,
                     **{SHORT[s]: f"<span class='{'yes' if d == 'eligible' else 'no'}'>{'INDETERMINATE (review)' if d == 'indeterminate' else d}</span>"
                        for s, d in dec.items()}})
        for j, c in enumerate(r["criteria"]):
            vals = {s: cases[s]["trace"][k]["criteria"][j] for s in srcs}
            rows.append({"criterion": "&nbsp;&nbsp;&nbsp;" + esc(c["criterion"]), "_diff": len({v["pass"] for v in vals.values()}) > 1,
                         **{SHORT[s]: f"{v['value']:g} " + ("✓" if v["pass"] else "<span class='no'>✗</span>" if v["pass"] is False else "<span class='no'>? not assessable</span>") for s, v in vals.items()}})
    out.append(table(rows, cols, lambda r: r["_diff"], raw=frozenset(cols)))
    return out


def appendix(cases: dict) -> list[str]:
    """Folded appendix: every lesion and organ background uptake on the expert outlines (reference tables only)."""
    c = cases.get("expert") or next(iter(cases.values()))
    out = ["<h2>Appendix</h2>"]
    out.append(fold(f"All PSMA lesions, expert ({len(c['psma_lesions'])})",
                    table(c["psma_lesions"], ["id", "site", "suv_max", "vol_ml", "long_axis_mm", "therap_target", "below_suvmax_10",
                                              "at_or_below_liver"], lambda r: r["below_suvmax_10"] or r["at_or_below_liver"])))
    out.append(fold(f"All FDG lesions, expert ({len(c['fdg_lesions'])})",
                    table(c["fdg_lesions"], ["id", "site", "fdg_suv_max", "vol_ml", "outside_psma_ml", "status"],
                          lambda r: r["status"] == "discordant")))
    out.append(fold("Organ background uptake", table(c.get("organs", []), ["region", "organ", "psma_suv_mean", "psma_suv_max",
                                                                          "fdg_suv_mean", "fdg_suv_max"])))
    return out


def pipeline(pid: str, reports: dict) -> list[str]:
    """Part A: what the automated chain decided on its own (model outlines, QC, rules, MedGemma); no expert input."""
    p = PIPE.get(pid)
    if p is None:
        return ["<h2>A. Automated pipeline</h2><p class='muted'>not built</p>"]
    c, q = p["case"], p["qc"]
    cls = "no" if q["status"] == "REVIEW" else "yes"
    out = ["<h2>A. Automated pipeline (no expert input)</h2>",
           "<p class='muted'>AI segmentation (harmonised) → automatic quality checks → eligibility rules → MedGemma report. "
           "The expert outlines are not used anywhere in part A.</p>",
           f"<p style='font-size:15px'>Pipeline status: <span class='{cls}'>{q['status']}</span>"
           + (f" — {esc('; '.join(q['reasons']))}" if q["reasons"] else " — no flag raised") + "</p>",
           "<h3>A1. Segmentation and quality checks</h3>",
           table([{"tracer": t, "lesions": x["model_n"], "volume mL": x["model_ml"],
                    "unexplained uptake mL": "not computed yet" if x["unexplained_ml"] is None else x["unexplained_ml"],
                    "QC": x["status"].upper(), "_f": x["status"] == "flag",
                    "findings": "; ".join(f["detail"] for f in x["flags"]) or "none"} for t, x in q["tracers"].items()],
                 ["tracer", "lesions", "volume mL", "unexplained uptake mL", "QC", "findings"], lambda r: r["_f"]),
           figs([("Model contours (harmonised)", c.get("mip_png")), ("PSMA PET/CT fusion", (c.get("fused_png") or {}).get("PSMA")),
                 ("FDG PET/CT fusion", (c.get("fused_png") or {}).get("FDG"))]),
           "<h3>A2. Eligibility from the model outlines</h3>",
           table([{"rule": esc(r["rule"]), "decision": f"<span class='{'yes' if r['decision'] == 'eligible' else 'no'}'>"
                   f"{'INDETERMINATE (review)' if r['decision'] == 'indeterminate' else r['decision']}</span>",
                   "criteria": "<br>".join(f"{esc(k['criterion'])}: {k['value']:g} " + ("✓" if k["pass"] else
                               "<span class='no'>✗</span>" if k["pass"] is False else "<span class='no'>? not assessable</span>")
                               for k in r["criteria"])} for r in c["trace"]], ["rule", "decision", "criteria"],
                 raw=frozenset(["rule", "decision", "criteria"])),
           "<h3>A3. Report (MedGemma 2, zero-shot, sees only the model outlines)</h3>"]
    rep = reports.get("pipeline")
    if rep:
        out += [f"<p class='muted'>{esc(rep['model'])} · prompt v{esc(rep['prompt_version'])}</p>",
                f"<div class='mg'>{esc(rep['report'])}</div>",
                "<p class='muted'><b>Q2.</b> Is the AI physician's report correct? Facts checked against the data:</p>",
                check_line(check({**c, "quality_control": qc_as_shown(q, rep["prompt_version"])}, rep, set()))]
    else:
        out.append("<p class='muted'>not generated yet</p>")
    return out


def verdict_section(pid: str, reports: dict | None = None) -> list[str]:
    """Part B3: for each pipeline variant, was it right to release or flag this patient? (expert used here only)."""
    e = EVAL.get(pid)
    if e is None:
        return []
    why = "; ".join(x for x in (f"wrong automatic decisions: {e['wrong_decisions']}" if e["wrong_decisions"] else "",
                                f"segmentation failure: {e['seg_failures']}" if e["seg_failures"] else "") if x)
    rows = []
    for v, desc in VARIANT_TEXT.items():
        r = e.get(f"{v}_review", "")
        if r == "":
            rows.append({"variant": v, "pipeline": desc, "decision": "not run yet", "verdict": ""}); continue
        flagged, need = r == "True", e[f"{v}_needs_review"] == "True"
        verdict = ("<span class='yes'>correct</span>" if flagged == need else
                   "<span class='no'>SILENT ERROR: released without review</span>" if need else "<span class='no'>false alarm</span>")
        rows.append({"variant": v, "pipeline": desc, "decision": "REVIEW" if flagged else "AUTO", "verdict": verdict})
    return ["<h2>Q3. Did the AI physician (or a fixed rule) ask for a human check when needed?</h2>",
            f"<p>Expert comparison: <b>{'needs review' if why else 'no review needed'}</b>{' — ' + esc(why) if why else ''}</p>",
            table(rows, ["variant", "pipeline", "decision", "verdict"], raw=frozenset(["verdict"]))] + arm_texts(pid, reports or {})


def arm_texts(pid: str, reports: dict) -> list[str]:
    """Folded block with MedGemma's own words in each Q3 decision arm (M1-M3), so a reader can see why it flagged.

    Args: pid patient ID; reports source -> report row (arm rows have source M1/M2/M3).
    Returns: HTML lines, empty when no arm reports were passed in."""
    out = [f"<p><b>{a}, {esc(t)}</b></p><pre style='white-space:pre-wrap'>{esc(reports[a]['report'])}</pre>"
           for a, t in ARM_TEXT.items() if a in reports]  # only arms that ran for this patient
    return ["<details><summary>AI physician's review text in each setup (M1-M3)</summary>", *out, "</details>"] if out else []


def render_patient(pid: str, cases: dict, reports: dict, fps: dict) -> str:
    """The report document for one patient (cases: source -> v3 case; reports: source -> report row).
    Order (user decision 2026-12-08): A. the automated chain on its own, then B. comparison with the expert."""
    c = cases.get("expert") or next(iter(cases.values()))
    out = [f"<html><head><meta charset='utf-8'><title>{esc(pid)}</title><style>{CSS}</style></head><body>", header(pid, c)]
    out += pipeline(pid, reports) + ["<h2 style='margin-top:44px'>B. Comparison with the expert (evaluation)</h2>"]
    out += seg_review(pid, reports.get("review")) + eligibility(cases) + verdict_section(pid, reports) + appendix(cases)
    out.append(f"<div class='foot'>{img(LOGO)}<p class='muted'>VeriTomiX · TheraTrace-Check</p></div></body></html>")
    return "\n".join(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--reports", nargs="*", default=[]); ap.add_argument("--only")
    a = ap.parse_args()
    os.makedirs("drive_sync/reports_html", exist_ok=True)
    reps = defaultdict(dict)
    for path in a.reports:
        for r in map(json.loads, open(path)):
            reps[r["patient"]][r["source"]] = r  # later files override earlier ones
    fps = json.load(open("drive_sync/cases/fp_ids.json"))
    if os.path.exists("drive_sync/cases/review_cases.jsonl"):
        REVIEWS.update({rc["patient"]: rc for rc in map(json.loads, open("drive_sync/cases/review_cases.jsonl"))})
    THR.update({p: {tr: t["expert_threshold_suv"] for tr, t in rc["tracers"].items()} for p, rc in REVIEWS.items()})
    if os.path.exists("drive_sync/cases/review_cases_raw.jsonl"):
        REVIEWS_RAW.update({rc["patient"]: rc for rc in map(json.loads, open("drive_sync/cases/review_cases_raw.jsonl"))})
    if os.path.exists("drive_sync/cases/pipeline.jsonl"):
        PIPE.update({r["patient"]: r for r in map(json.loads, open("drive_sync/cases/pipeline.jsonl"))})
    if os.path.exists("docs/eval_qc.csv"):
        import csv
        EVAL.update({r["patient"]: r for r in csv.DictReader(open("docs/eval_qc.csv"))})
    by_pid = defaultdict(dict)
    for c in map(json.loads, open("drive_sync/cases/cases_v3.jsonl")):
        if not a.only or c["patient"] == a.only:
            by_pid[c["patient"]][c["source"]] = c
    for pid, cases in by_pid.items():
        open(f"drive_sync/reports_html/{pid}.html", "w").write(render_patient(pid, cases, reps[pid], fps))
    print("wrote", len(by_pid), "report documents to drive_sync/reports_html/")
