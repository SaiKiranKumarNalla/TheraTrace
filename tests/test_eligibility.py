"""Claims: each rule's decision equals the AND of its criteria; failing criterion is visible in the trace."""
from petct.eligibility import evaluate

BASE = dict(psma_suvmax=34.2, min_lesion_suvmax=11.8, n_measurable=5, n_lesions_below_liver=0, liver_suvmean=5.0,
            discordant_ml_m5=0.0, discordant_ml_m10=0.0, discordant_ml_m15=0.0, n_targets=3, target_min_suvmax=11.8)


def test_all_pass_eligible():
    """A patient meeting every criterion is eligible under all three rules."""
    assert {r["rule"]: r["decision"] for r in evaluate(BASE)} == {"TheraP": "eligible", "VISION": "eligible", "FDG_screen": "eligible"}


def test_discordance_excludes_therap_not_vision():
    """12.4 mL FDG+/PSMA- disease: TheraP and FDG screen ineligible, VISION (PSMA-only) still eligible; trace names the reason."""
    r = {x["rule"]: x for x in evaluate({**BASE, "discordant_ml_m10": 12.4})}
    assert r["TheraP"]["decision"] == "ineligible" and r["VISION"]["decision"] == "eligible"
    failed = [c for c in r["TheraP"]["criteria"] if not c["pass"]]
    assert len(failed) == 1 and failed[0]["value"] == 12.4


def test_margin_and_cut_are_used():
    """The chosen margin's column and the volume cut-off drive the decision."""
    m = {**BASE, "discordant_ml_m5": 3.0, "discordant_ml_m10": 0.5}
    assert evaluate(m, margin_mm=5)[2]["decision"] == "ineligible"
    assert evaluate(m, margin_mm=10)[2]["decision"] == "eligible"
    assert evaluate(m, margin_mm=5, disc_ml_cut=5.0)[2]["decision"] == "eligible"


def test_low_uptake_lesion_fails_therap_and_vision():
    """A target lesion (long axis >= 10 mm) below SUVmax 10 and below liver fails TheraP (rules 2.0) and VISION."""
    r = {x["rule"]: x["decision"] for x in evaluate({**BASE, "min_lesion_suvmax": 4.0, "target_min_suvmax": 4.0,
                                                     "n_lesions_below_liver": 1})}
    assert r["TheraP"] == "ineligible" and r["VISION"] == "ineligible"


def test_therap_targets_recist_like():
    """Targets are the <= 5 lesions with long axis >= 10 mm, largest first: a faint 8 mm lesion is ignored, a faint 6th-largest is ignored."""
    from petct.eligibility import therap_targets
    les = [(30, 40), (25, 35), (22, 30), (18, 25), (15, 20), (4, 12), (3, 8)]  # (SUVmax, long axis mm)
    assert therap_targets(les) == (5, 15)
    assert therap_targets([(3, 8)])[0] == 0


def test_recist_vs_legacy_therap():
    """A faint non-target lesion makes legacy TheraP ineligible but not RECIST-like TheraP; no target lesion is not met."""
    m = {**BASE, "min_lesion_suvmax": 4.0}  # some small faint lesion, targets all >= 10
    assert evaluate(m)[0]["decision"] == "eligible" and evaluate(m, therap="all_measurable")[0]["decision"] == "ineligible"
    assert evaluate({**m, "n_targets": 0, "target_min_suvmax": float("nan")})[0]["decision"] == "ineligible"
    assert evaluate(m)[0]["version"] == "2.1" and evaluate(m, therap="all_measurable")[0]["version"] == "1.0"


def test_empty_fdg_is_indeterminate_not_eligible():
    """Rules 2.1: with no FDG lesion segmented, the FDG criterion is not assessable, so TheraP and FDG screen are
    'indeterminate' (review) instead of eligible; VISION (PSMA only) is unaffected (train_0098 failure mode)."""
    r = {x["rule"]: x for x in evaluate({**BASE, "fdg_n_lesions": 0})}
    assert r["TheraP"]["decision"] == "indeterminate" and r["FDG_screen"]["decision"] == "indeterminate"
    assert r["VISION"]["decision"] == "eligible"
    assert r["FDG_screen"]["criteria"][0]["pass"] is None and "empty" in r["FDG_screen"]["criteria"][0]["note"]


def test_failing_criterion_beats_not_assessable():
    """A failing PSMA criterion still makes TheraP ineligible when FDG cannot be assessed; FDG present -> 2.0 behaviour."""
    r = {x["rule"]: x["decision"] for x in evaluate({**BASE, "fdg_n_lesions": 0, "psma_suvmax": 12.0})}
    assert r["TheraP"] == "ineligible" and r["FDG_screen"] == "indeterminate"
    assert evaluate({**BASE, "fdg_n_lesions": 4})[2]["decision"] == "eligible"
