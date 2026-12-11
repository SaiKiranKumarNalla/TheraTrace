"""Stage 4 (local backend): generate MedGemma reviews/reports on a local CUDA GPU or a Colab GPU runtime.

Same inputs, prompts, decoding and outputs as ``scripts/pipeline/modal_report.py`` (the cloud backend used for the
published results), so results are interchangeable.

GPU memory: 4b needs ~24 GB; 26b needs ~80 GB (A100/H100 80 GB) in BF16.
Requires: pip install -r requirements-gpu.txt, and access to the gated MedGemma repos (huggingface-cli login).

Usage (from repo root):
    PYTHONPATH=src python scripts/pipeline/review_local.py --inputs drive_sync/cases/qc_arms.jsonl --model 4b --limit 1
    PYTHONPATH=src python scripts/pipeline/review_local.py --inputs drive_sync/cases/qc_arms.jsonl --model 26b
"""
from __future__ import annotations

import argparse  # command-line options
import json  # JSONL output
import sys  # src on the path when run from the repo root

sys.path.insert(0, "src")
from petct import medgemma  # noqa: E402  shared job building and generation


def main() -> None:
    """Parse options, generate the pending reports in batches and append them to the output JSONL."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", default="drive_sync/cases/qc_arms.jsonl", help="input JSONL (comma-separated for several)")
    ap.add_argument("--model", default="26b", choices=sorted(medgemma.MODELS), help="MedGemma size")
    ap.add_argument("--prompt", default="v3", help="prompt variant for case files (v3, v31, v32)")
    ap.add_argument("--arm", default="image", help="arm for v2 case files (image or text)")
    ap.add_argument("--limit", type=int, default=0, help="first N rows only (smoke test)")
    ap.add_argument("--patient", default="", help="one patient only")
    ap.add_argument("--source", default="", help="one label source only")
    ap.add_argument("--batch", type=int, default=10, help="reports written to disk after every batch")
    ap.add_argument("--cache-dir", default=None, help="Hugging Face cache (e.g. a Drive folder on Colab)")
    a = ap.parse_args()
    for one in a.inputs.split(","):
        kind, jobs = medgemma.pending_jobs(one, a.model, a.prompt, a.arm, a.limit, a.patient, a.source)
        if not jobs:
            print(f"{one}: nothing to do, all requested reports exist"); continue
        path = medgemma.output_path(kind, a.model, a.prompt, a.arm, smoke=bool(a.limit or a.patient))
        for i in range(0, len(jobs), a.batch):  # save as we go: an interruption loses at most one batch
            out = medgemma.generate(medgemma.MODELS[a.model], jobs[i:i + a.batch], cache_dir=a.cache_dir)
            with open(path, "a") as f:
                f.writelines(json.dumps(r) + "\n" for r in out)
            print(f"wrote {path}: +{len(out)} reports ({i + len(out)}/{len(jobs)})", flush=True)


if __name__ == "__main__":
    main()
