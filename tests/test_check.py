"""Tests for petct.check (TheraTrace-Check) and petct.reporter on hand-built tables and reports.

Synthetic only (AGENTS.md rule 6). SUV in SUVbw g/mL, volumes mL, distances mm. Each test's docstring states its claim.
"""
from __future__ import annotations

import json  # prompt payload round-trip
import math  # NaN checks

import pytest  # raises

from petct.check import check_report, extract_numbers, parse_eligibility
from petct.eligibility import evaluate
from petct.reporter import build_messages

MEAS = dict(psma_suvmax=38.63, min_lesion_suvmax=3.49, n_measurable=16, n_lesions_below_liver=10,
            liver_suvmean=5.2, discordant_ml_m5=2.0, discordant_ml_m10=0.94, discordant_ml_m15=0.5,
            n_targets=5, target_min_suvmax=3.49)  # train_0001-like


def _table() -> dict:
    """Minimal build_report_table-shaped dict with the real rules trace (TheraP & VISION ineligible, FDG eligible)."""
    return {"patient": {"psma_suvmax": 38.6, "fdg_suvmax": 12.4, "psma_ttb_ml": 153.2, "tlg_total": 410.7,
                        "dmax_mm": 312, "liver_suvmean": 5.2, "fdg_psma_neg_ml": 0.9,
                        "disease_pattern": {"pattern": "disseminated (>5)", "n_lesions": 16,
                                            "regions": {"bone": 12, "nodal": 4, "visceral": 0, "prostate_pelvis": 0}}},
            "lesions": [{"organ": "vertebrae_L3", "suv_max": 38.6, "vol_ml": 12.1, "long_axis_mm": 34, "short_axis_mm": 21}],
            "trace": evaluate(MEAS)}


GOOD = """FINDINGS: Disseminated disease with 16 lesions (12 bone, 4 nodal). Highest PSMA SUVmax 38.6 in L3, 12.1 mL,
34 mm. Liver SUVmean 5.2. FDG+/PSMA- volume 0.9 mL. Dmax 31.2 cm. TLG 410.7 g·mL.
IMPRESSION: Extensive PSMA-avid disease.
ELIGIBILITY:
TheraP: ineligible — some measurable lesions have SUVmax below 10
VISION: ineligible — 10 lesions at or below liver uptake
FDG_screen: eligible — no FDG+/PSMA- disease above 1.0 mL"""


def test_faithful_report_passes():
    """A report quoting only table values (incl. cm conversion and threshold numbers) with correct decisions and reasons is faithful."""
    r = check_report(GOOD, _table())
    assert r["summary"]["n_unsupported"] == 0, [n for n in r["numbers"] if not n["supported"]]
    assert r["summary"]["decision_accuracy"] == 1.0 and r["summary"]["reason_accuracy"] == 1.0
    assert r["summary"]["faithful"] is True


def test_wrong_number_flagged():
    """Changing one SUV value (38.6 -> 36.8, a digit transposition) yields exactly one unsupported number."""
    r = check_report(GOOD.replace("SUVmax 38.6", "SUVmax 36.8"), _table())
    bad = [n for n in r["numbers"] if not n["supported"]]
    assert [n["text"] for n in bad] == ["36.8"] and r["summary"]["faithful"] is False


def test_unit_mismatch_flagged():
    """A table SUV value quoted as a volume (38.6 mL) is unsupported: matching is unit-aware."""
    r = check_report(GOOD.replace("12.1 mL", "38.6 mL"), _table())
    assert r["summary"]["n_unsupported"] == 1


def test_rounding_allowed_but_not_overrounding():
    """'39' is a valid rounding of 38.6 (accepted); '38' is not (rejected)."""
    assert check_report(GOOD.replace("SUVmax 38.6", "SUVmax 39"), _table())["summary"]["n_unsupported"] == 0
    assert check_report(GOOD.replace("SUVmax 38.6", "SUVmax 38"), _table())["summary"]["n_unsupported"] == 1


def test_identifiers_not_counted():
    """Numbers after 'lesion'/'#' are identifiers, not measurements, and are not extracted."""
    assert extract_numbers("lesion 7 and #3 noted") == []


def test_flipped_decision_flagged():
    """Stating FDG_screen ineligible when the trace says eligible fails the decision check."""
    r = check_report(GOOD.replace("FDG_screen: eligible", "FDG_screen: ineligible"), _table())
    assert r["summary"]["decision_accuracy"] == pytest.approx(2 / 3)


def test_wrong_and_spurious_reason():
    """TheraP ineligible because of SUVmax >= 20 (which passed) gives reason_ok False and one spurious criterion."""
    r = check_report(GOOD.replace("some measurable lesions have SUVmax below 10", "PSMA SUVmax under 20"), _table())
    therap = next(d for d in r["decisions"] if d["rule"] == "TheraP")
    assert therap["reason_ok"] is False and therap["spurious"] == ["PSMA SUVmax >= 20"]


def test_omitted_rule_and_parsing_variants():
    """'not eligible' parses as ineligible, 'FDG screen' matches FDG_screen, and a missing rule line scores as wrong."""
    p = parse_eligibility("TheraP: not eligible - x\nFDG screen: eligible")
    assert p["TheraP"]["decision"] == "ineligible" and p["FDG_screen"]["decision"] == "eligible" and "VISION" not in p
    r = check_report("TheraP: not eligible — below 10", _table())
    assert r["summary"]["decision_accuracy"] == pytest.approx(1 / 3) and math.isnan(r["summary"]["number_precision"]) is False


def test_messages_contain_table_and_reject_nan():
    """build_messages embeds the table as strict JSON and refuses NaN values."""
    t = _table()
    msg = build_messages(t)
    data = msg[1]["content"][0]["text"].split("DATA:\n")[1].split("\n\n")[0]
    assert json.loads(data)["patient"]["psma_suvmax"] == 38.6
    t["patient"]["fdg_suvmax"] = float("nan")
    with pytest.raises(ValueError):
        build_messages(t)


def test_isotope_names_not_numbers():
    """'177Lu-PSMA', 'Lu-177' and '68Ga' are tracer names: no number is extracted from them."""
    assert extract_numbers("eligible for 177Lu-PSMA (Lu-177) after 68Ga-PSMA PET") == []


def test_rule_on_same_line_as_section_header():
    """'ELIGIBILITY: TheraP: ineligible' (rule on the header line, as MedGemma 2 4B wrote it) still parses."""
    assert parse_eligibility("ELIGIBILITY: TheraP: ineligible — x\nVISION: eligible")["TheraP"]["decision"] == "ineligible"


def test_liver_criterion_wording_not_spurious_measurable():
    """Citing VISION's failing liver criterion verbatim does not also count as citing the passing '>= 1 measurable' criterion."""
    r = check_report(GOOD.replace("10 lesions at or below liver uptake", "no measurable lesion with SUVmax <= liver SUVmean"), _table())
    vision = next(d for d in r["decisions"] if d["rule"] == "VISION")
    assert vision["reason_ok"] is True and vision["spurious"] == []


def test_count_before_tracer_word_kept():
    """'3 FDG-avid lesions' is a count, not an isotope name: it is still extracted."""
    assert [n["text"] for n in extract_numbers("3 FDG-avid lesions")] == ["3"]


def _status_case():
    """Minimal case: F1 discordant, F2 concordant, P1 above liver (for the E31 status-word tests)."""
    les = lambda i, st, site: {"id": i, "status": st, "site": site, "below_suvmax_10": False, "at_or_below_liver": False}
    return {"psma_lesions": [les("P1", None, "colon")], "fdg_lesions": [les("F1", "discordant", "liver"), les("F2", "concordant", "rib")],
            "trace": []}  # no rules: these tests only score status words


def test_negated_correspondence_is_discordant():
    """'without corresponding PSMA uptake' is a correct discordant claim for a discordant lesion, not a concordant one (E31)."""
    from petct.check import check_anatomy
    r = check_anatomy("F1 shows FDG uptake without corresponding PSMA uptake.", _status_case(), numbers="check")
    assert not [e for e in r["errors"] if e["type"] == "wrong_status"]
    r = check_anatomy("F2 shows FDG uptake without corresponding PSMA uptake.", _status_case(), numbers="check")
    assert [e["id"] for e in r["errors"] if e["type"] == "wrong_status"] == ["F2"]  # concordant lesion called discordant


def test_size_statement_is_not_below_uptake():
    """'below the 10 mm long-axis threshold' is about size, so it is not scored as a below-uptake claim (E31)."""
    from petct.check import check_anatomy
    r = check_anatomy("P1 is below the 10 mm long axis threshold.", _status_case(), numbers="check")
    assert not [e for e in r["errors"] if e["type"] == "wrong_status"]


def test_contrast_clauses_scored_separately():
    """'F2 is concordant, while F1 is PSMA-negative' is two correct claims: each clause is scored on its own (E31)."""
    from petct.check import check_anatomy
    r = check_anatomy("F2 shows a PSMA match and is concordant, while F1 is PSMA-negative.", _status_case(), numbers="check")
    assert not [e for e in r["errors"] if e["type"] == "wrong_status"]
