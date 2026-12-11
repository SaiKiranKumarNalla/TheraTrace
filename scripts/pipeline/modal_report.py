"""Stage 4 (cloud backend): generate MedGemma reviews/reports on a Modal GPU.

This is how the published results were produced (MedGemma 2 26B-A4B on an A100 80 GB). With a suitable local GPU,
use ``scripts/pipeline/review_local.py`` instead; both share ``petct.medgemma`` and write identical outputs.

Usage (from repo root, after `modal setup` and `modal secret create huggingface HF_TOKEN=...`):
    PYTHONPATH=src modal run scripts/pipeline/modal_report.py --inputs drive_sync/cases/qc_arms.jsonl --model 26b --limit 1   # smoke test
    PYTHONPATH=src modal run scripts/pipeline/modal_report.py --inputs drive_sync/cases/qc_arms.jsonl --model 26b            # full run

Only derived JSON and 2D projection PNGs are sent to Modal; image volumes never leave the data store.
Spend is estimated per batch into drive_sync/cases/modal_spend.csv and the run stops near BUDGET_USD.
"""
from __future__ import annotations

import json  # JSONL output
import os  # spend ledger

import modal

from petct import medgemma  # shared job building and generation

GPU = {"4b": "L40S", "26b": "A100-80GB"}  # Modal GPU per model size
GPU_USD_PER_S = {"L40S": 0.000553, "A100-80GB": 0.000747}  # modal.com/pricing, 2026-12-07; cost estimates only
BUDGET_USD = 30.0  # project budget on Modal (user decision 2026-12-07)
LEDGER = "drive_sync/cases/modal_spend.csv"  # running estimate of spend

image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch>=2.5", "transformers>=5.15.0", "accelerate>=1.0", "torchvision", "pillow")  # per the model card
         .add_local_python_source("petct", copy=False))  # src/petct must be on PYTHONPATH locally
weights = modal.Volume.from_name("medgemma-weights", create_if_missing=True)  # weights cached across runs
app = modal.App("theratrace-reporter", image=image)
SECRETS = [modal.Secret.from_name("huggingface")]  # HF_TOKEN for the gated repos
VOLS = {"/weights": weights}


def _run(repo: str, jobs: list[dict]) -> list[dict]:
    """Generate on the Modal container and persist any newly downloaded weights."""
    out = medgemma.generate(repo, jobs, cache_dir="/weights")
    weights.commit()  # keep the weights for the next run
    return out


@app.function(gpu=GPU["4b"], timeout=2 * 3600, secrets=SECRETS, volumes=VOLS)
def gen_4b(repo: str, jobs: list[dict]) -> list[dict]:
    """MedGemma 2 4B on an L40S (48 GB)."""
    return _run(repo, jobs)


# max_containers=1 + scaledown_window: consecutive batches reuse one warm container (model loaded once)
@app.function(gpu=GPU["26b"], timeout=2 * 3600, secrets=SECRETS, volumes=VOLS, max_containers=1, scaledown_window=300)
def gen_26b(repo: str, jobs: list[dict]) -> list[dict]:
    """MedGemma 2 26B-A4B on an A100 80 GB."""
    return _run(repo, jobs)


@app.local_entrypoint()
def main(inputs: str = "drive_sync/cases/qc_arms.jsonl", model: str = "26b", arm: str = "image", limit: int = 0,
         patient: str = "", source: str = "", prompt: str = "v3", batch: int = 20):
    """Build jobs locally, generate on Modal in batches, append reports to the output JSONL.

    Args:
        inputs: input JSONL (several comma-separated files share one warm container).
        model: "4b" or "26b".
        arm, prompt: prompt variants (see petct.medgemma.build_job).
        limit, patient, source: filters for smoke tests.
        batch: jobs per remote call; results are saved after each batch.
    """
    for one in inputs.split(","):
        kind, jobs = medgemma.pending_jobs(one, model, prompt, arm, limit, patient, source)
        if not jobs:
            print(f"{one}: nothing to do, all requested reports exist"); continue
        path = medgemma.output_path(kind, model, prompt, arm, smoke=bool(limit or patient))
        fn = gen_4b if model == "4b" else gen_26b
        spent = sum(float(l.split(",")[3]) for l in open(LEDGER)) if os.path.exists(LEDGER) else 0.0
        for i in range(0, len(jobs), batch):  # a failure loses at most one batch
            if spent >= BUDGET_USD - 2:  # stop with a margin before the budget
                print(f"budget guard: ~${spent:.2f} spent, stopping"); return
            out = fn.remote(medgemma.MODELS[model], jobs[i:i + batch])
            with open(path, "a") as f:  # append: runs accumulate, resume skips finished reports
                f.writelines(json.dumps(r) + "\n" for r in out)
            gpu_s = sum(r["gen_seconds"] + r["load_seconds"] for r in out)
            usd = gpu_s * GPU_USD_PER_S[GPU[model]]
            spent += usd
            print(f"wrote {path}: +{len(out)} reports, ~${usd:.2f} (total ~${spent:.2f} of ${BUDGET_USD:.0f})", flush=True)
            with open(LEDGER, "a") as f:
                f.write(f"{model},{len(out)},{gpu_s:.0f},{usd:.2f}\n")
