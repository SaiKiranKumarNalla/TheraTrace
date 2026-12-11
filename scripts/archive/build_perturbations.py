"""Build perturbed v3 cases: does MedGemma notice broken inputs? (truth kept locally, never sent to the model)

Picks N patients (default 5, seed 42) from cases_v3.jsonl with the harmonised source and >= 1 PSMA lesion, and
applies every petct.perturb kind to each. image_mismatch uses the next picked patient's MIP.
Output: drive_sync/cases/perturb_cases.jsonl rows {patient, source: "harm|<kind>", case, truth}.
Cost note: N x 6 generations; at ~$0.3 per 26B report, N=5 is ~$9.
Usage: python scripts/archive/build_perturbations.py [N]
"""
import json, random, sys
sys.path.insert(0, "src")
from petct.perturb import KINDS, perturb  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 5
SEED = 42
cases = [c for c in map(json.loads, open("drive_sync/cases/cases_v3.jsonl")) if c["source"] == "harm" and c["psma_lesions"]]
pick = random.Random(SEED).sample(cases, N)  # seeded patient choice
with open("drive_sync/cases/perturb_cases.jsonl", "w") as f:
    for j, c in enumerate(pick):
        other = pick[(j + 1) % N]["mip_png"]  # another patient's MIP for image_mismatch
        for k in KINDS:
            pc, truth = perturb(c, k, seed=SEED, other_mip=other)
            f.write(json.dumps({"patient": c["patient"], "source": f"harm|{k}", "case": pc, "truth": truth}, allow_nan=False) + "\n")
print("wrote", N * len(KINDS), "perturbed cases for", [c["patient"] for c in pick])
