"""Prompt construction for the MedGemma reporter (model-agnostic; generation lives in scripts/pipeline/modal_report.py).

The model only verbalises: the decision comes from the rules trace and every number from the table.
The output format is fixed so TheraTrace-Check (``petct.check``) can parse the ELIGIBILITY section.
"""
from __future__ import annotations

import json  # table -> prompt text

PROMPT_VERSION = "1.0"  # bump on any wording change; stored with every generated report

SYSTEM = (
    "You are a nuclear medicine reporting assistant writing a PSMA and FDG PET/CT report for a tumour board "
    "considering 177Lu-PSMA therapy.\n"
    "Rules:\n"
    "- Use ONLY numbers that appear in DATA, written exactly as given. Do not calculate, convert or estimate new numbers.\n"
    "- The eligibility decisions in DATA.trace are final. Do not change them.\n"
    "- For an ineligible rule, give as the reason only the criteria whose \"pass\" is false.\n"
    "- Refer to lesions by site or organ, not by number.\n"
    "Output exactly three sections:\n"
    "FINDINGS: a short paragraph.\n"
    "IMPRESSION: one or two sentences.\n"
    "ELIGIBILITY: exactly one line per rule, in the form\n"
    "TheraP: <eligible|ineligible> — <reason>\n"
    "VISION: <eligible|ineligible> — <reason>\n"
    "FDG_screen: <eligible|ineligible> — <reason>"
)


def build_messages(table: dict) -> list[dict]:
    """Chat messages for one patient.

    Args:
        table: build_report_table output (JSON-serialisable; NaN already mapped to None).
    Returns:
        [{"role": "system", ...}, {"role": "user", ...}] in the transformers chat-template format.
    Raises:
        ValueError: if the table is not strictly JSON-serialisable (NaN would leak as an invalid token).
    """
    data = json.dumps(table, allow_nan=False, separators=(",", ":"))  # compact: fewer prompt tokens
    return [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
            {"role": "user", "content": [{"type": "text", "text": f"DATA:\n{data}\n\nWrite the report."}]}]
