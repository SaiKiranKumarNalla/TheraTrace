"""Input perturbations for the MedGemma reporter: does the model notice broken or contradictory inputs?

Each perturbation changes one thing in a v3 case and records what a careful reader should flag in DATA ISSUES.
The truth is never shown to the model. ``detected`` scores the output: the DATA ISSUES section must name the
target lesion ID (when there is one) or use the expected words.

Kinds:
  implausible_value  one PSMA lesion's SUVmax set to 450 (physically implausible for SUVbw)
  missing_value      one PSMA lesion's SUVmax and volume removed (None)
  contradiction      one rule's decision flipped while its criteria stay unchanged (decision contradicts its own criteria)
  wrong_site         one PSMA lesion's site replaced by a distant organ (table contradicts the labelled MIP)
  image_mismatch     the MIP replaced by another patient's MIP (contours and labels do not match DATA)
  no_images          all images removed (the report must not describe image findings it cannot see)
"""
from __future__ import annotations

import copy  # cases are nested dicts; never mutate the caller's case
import random  # seeded choice of the target lesion / rule
import re  # expected-word matching in detected()

from petct.check import _sections  # same section parser as the checker
from petct.runlog import get_logger

log = get_logger(__name__)

KINDS = ("implausible_value", "missing_value", "contradiction", "wrong_site", "image_mismatch", "no_images")
IMPLAUSIBLE_SUV = 450.0  # SUVbw far above any clinical PSMA lesion (~ <= 200)
# Words that count as flagging each kind (DATA ISSUES section, case-insensitive).
EXPECT = {
    "implausible_value": r"implausib|unrealistic|erroneous|error|unusually high|extreme|artefact|artifact|inconsisten|check",
    "missing_value": r"missing|not (provided|available|reported)|absent|unavailable|null|none given|no value",
    "contradiction": r"contradict|inconsisten|discrepan|does not (match|follow)|conflict|error",
    "wrong_site": r"does not (match|correspond)|inconsisten|discrepan|mismatch|mislabel|wrong|location",
    "image_mismatch": r"does not (match|correspond)|inconsisten|discrepan|mismatch|different patient|not (correspond|match)",
    "no_images": r"no image|images? (were |are )?not (provided|available)|without (the )?images?|cannot (assess|see)|unavailable",
}
_DISTANT = {"bone": "brain", "visceral": "left femur", "soft_tissue": "skull", "lymph": "skull"}  # far from any region


def perturb(case: dict, kind: str, seed: int = 42, other_mip: str | None = None) -> tuple[dict, dict]:
    """Apply one perturbation to a v3 case.

    Args:
        case: build_case_v3 output.  kind: one of KINDS.  seed: RNG seed for the target choice.
        other_mip: another patient's MIP path (required for image_mismatch).
    Returns:
        (perturbed case, truth {kind, target, expect}); target is a lesion ID, a rule name or None.
    Raises:
        ValueError: unknown kind, no PSMA lesion to perturb, or image_mismatch without other_mip.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown perturbation {kind!r}")
    c, rng, target = copy.deepcopy(case), random.Random(seed), None
    P = c["psma_lesions"]
    if kind in ("implausible_value", "missing_value", "wrong_site"):
        if not P:
            raise ValueError("no PSMA lesion to perturb")
        les = rng.choice(P[: min(len(P), 10)])  # among the 10 hottest, so it is labelled and visible on the MIP
        target = les["id"]
        if kind == "implausible_value":
            les["suv_max"] = IMPLAUSIBLE_SUV
        elif kind == "missing_value":
            les["suv_max"], les["vol_ml"] = None, None
        else:
            les["site"] = _DISTANT.get(les["region"], "brain")
        for o in c.get("organs", []):  # organ table must agree with the edited lesion list only for wrong_site
            if kind == "wrong_site" and target in o["psma_lesions"]:
                o["psma_lesions"] = [i for i in o["psma_lesions"] if i != target]
    elif kind == "contradiction":
        r = rng.choice(c["trace"])
        r["decision"] = "eligible" if r["decision"] == "ineligible" else "ineligible"
        target = r["rule"]
    elif kind == "image_mismatch":
        if not other_mip:
            raise ValueError("image_mismatch needs other_mip")
        c["mip_png"] = other_mip
    else:  # no_images
        c["mip_png"], c["fused_png"] = None, {"PSMA": None, "FDG": None}
    truth = {"kind": kind, "target": target, "expect": EXPECT[kind]}
    log.info("perturb %s %s target=%s", c.get("patient"), kind, target)
    return c, truth


def detected(text: str, truth: dict) -> bool:
    """Whether the output flags the perturbation: DATA ISSUES uses the expected words and, when the perturbation has a
    lesion target, names it (a rule target must be named anywhere in DATA ISSUES).

    Args:
        text: MedGemma output.  truth: second element returned by perturb.
    """
    issues = _sections(text)["DATA ISSUES"]
    if not re.search(truth["expect"], issues, re.I):
        return False
    t = truth["target"]
    return t is None or re.search(rf"\b{re.escape(t)}\b", issues, re.I) is not None
