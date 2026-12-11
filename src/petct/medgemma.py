"""MedGemma review/report generation, independent of where the GPU is (Modal, Colab or a local workstation).

The same three pieces are used by every backend:
- ``build_job``: turn one input row into chat messages for the prompt version that matches the input file;
- ``output_path``: where the reports for that input kind are written;
- ``generate``: load the model once and decode one report per job (greedy, so reports are deterministic).

Backends: ``scripts/pipeline/modal_report.py`` (Modal cloud GPU) and ``scripts/pipeline/review_local.py`` (any local CUDA GPU).
"""
from __future__ import annotations

import base64  # images travel as base64 PNG inside the job rows
import io  # bytes -> PIL image
import time  # per-report timing, recorded in every output row

from petct.runlog import get_logger

log = get_logger(__name__)

MODELS = {  # short name -> Hugging Face repo id
    "4b": "google/medgemma-2-E4B-it",  # fits a 24 GB GPU in BF16
    "26b": "google/medgemma-2-26B-A4B-it",  # ~50 GB of BF16 weights: needs an 80 GB GPU (A100/H100)
}
MAX_NEW_TOKENS = 3072  # long enough for a two-tracer head-to-toe report

_LOADED: dict = {}  # repo -> (processor, model, revision, load seconds); reused while the process lives


def input_kind(row: dict) -> str:
    """Identify the input file type from the keys of its first row.

    Args:
        row: one parsed JSONL row.
    Returns:
        One of "qcarm", "pipeline", "review", "perturb", "v3", "v2", "table".
    """
    if "qc_arm" in row:  # qc_arms.jsonl: review arms M1/M2/M3
        return "qcarm"
    if "qc" in row:  # pipeline.jsonl: blind report on the model outlines
        return "pipeline"
    if "tracers" in row:  # review_cases.jsonl: expert vs model MIPs
        return "review"
    if "truth" in row:  # perturb_cases.jsonl: perturbed case, truth stays local
        return "perturb"
    if "organs" in row:  # cases_v3.jsonl: head-to-toe prompt
        return "v3"
    if "psma_lesions" in row:  # cases_v2.jsonl: anatomy prompt
        return "v2"
    return "table"  # docs/report_inputs.jsonl: v1 table prompt


def build_job(row: dict, kind: str, prompt: str = "v3", arm: str = "image") -> dict:
    """Build the generation request (chat messages + provenance) for one input row.

    Args:
        row: one input row (see ``input_kind``).
        kind: value returned by ``input_kind`` for this file.
        prompt: "v3" (default), "v31" (short) or "v32" (free form); only used for kind "v3".
        arm: "image" or "text"; only used for kind "v2".
    Returns:
        Dict with "patient", "source", "arm", "prompt_version" and "messages".
    """
    from petct import report_v2, reporter, seg_review  # prompt builders (imported lazily: no torch needed here)
    if kind == "qcarm":
        job = {"arm": row["qc_arm"], "prompt_version": report_v2.PROMPT_VERSION_V41,
               "messages": report_v2.build_messages_qc(row["case"], row["qc"], row["qc_arm"])}
    elif kind == "pipeline":
        job = {"arm": "pipeline", "prompt_version": report_v2.PROMPT_VERSION_V4,
               "messages": report_v2.build_messages_v4(row["case"], row["qc"])}
    elif kind == "review":
        job = {"arm": "review", "prompt_version": seg_review.REVIEW_VERSION, "messages": seg_review.build_messages_review(
            row, f"drive_sync/mips/{row['patient']}_expert.png", f"drive_sync/mips/{row['patient']}_harm.png")}
    elif kind == "perturb":
        job = {"arm": "perturb", "prompt_version": report_v2.PROMPT_VERSION_V3, "messages": report_v2.build_messages_v3(row["case"])}
    elif kind == "v3" and prompt == "v32":
        job = {"arm": "v32", "prompt_version": report_v2.PROMPT_VERSION_V32, "messages": report_v2.build_messages_v32(row)}
    elif kind == "v3" and prompt == "v31":
        job = {"arm": "v31", "prompt_version": report_v2.PROMPT_VERSION_V31, "messages": report_v2.build_messages_v31(row)}
    elif kind == "v3":
        job = {"arm": "v3_images", "prompt_version": report_v2.PROMPT_VERSION_V3, "messages": report_v2.build_messages_v3(row)}
    elif kind == "v2":
        job = {"arm": arm, "prompt_version": report_v2.PROMPT_VERSION,
               "messages": report_v2.build_messages_v2(row, with_image=arm == "image")}
    else:
        job = {"arm": "table", "prompt_version": reporter.PROMPT_VERSION, "messages": reporter.build_messages(row["table"])}
    return {"patient": row["patient"], "source": row.get("source", "review"), **job}  # review rows have no label source


def output_path(kind: str, model: str, prompt: str = "v3", arm: str = "image", smoke: bool = False) -> str:
    """Path of the reports JSONL for one input kind and model.

    Args:
        kind: value returned by ``input_kind``.
        model: "4b" or "26b".
        prompt: prompt variant for kind "v3".
        arm: arm for kind "v2".
        smoke: True for limited test runs (adds "_smoke" so they never mix with full runs).
    Returns:
        Relative path from the repository root.
    """
    tag = "_smoke" if smoke else ""
    name = {"qcarm": "qcarms", "pipeline": "pipeline", "review": "review", "perturb": "perturb",
            "v3": {"v31": "v31", "v32": "v32"}.get(prompt, "v3")}.get(kind)
    if kind == "table":
        return f"docs/reports_{model}{tag}.jsonl"  # v1 outputs lived in docs/
    if kind == "v2":
        return f"drive_sync/cases/reports_v2_{model}_{arm}{tag}.jsonl"
    return f"drive_sync/cases/reports_{name}_{model}{tag}.jsonl"


def pending_jobs(inputs: str, model: str, prompt: str = "v3", arm: str = "image", limit: int = 0,
                 patient: str = "", source: str = "") -> tuple[str, list[dict]]:
    """Read an input JSONL, apply filters, drop reports that already exist, and build the jobs.

    Args:
        inputs: path of the input JSONL.
        model: "4b" or "26b".
        prompt, arm: see ``build_job``.
        limit: keep only the first N rows (0 = all); for smoke tests.
        patient, source: optional filters on the patient id and label source.
    Returns:
        (input kind, list of jobs still to generate).
    """
    import glob  # existing report files
    import json  # JSONL rows
    from petct import report_v2
    rows = [json.loads(l) for l in open(inputs)]
    rows = [r for r in rows if (not patient or r["patient"] == patient) and (not source or r.get("source") == source)]
    rows = rows[:limit] if limit else rows
    if not rows:
        return "table", []
    kind = input_kind(rows[0])
    pv = report_v2.PROMPT_VERSION_V41 if kind == "qcarm" else {"v31": report_v2.PROMPT_VERSION_V31,
                                                                 "v32": report_v2.PROMPT_VERSION_V32}.get(prompt)
    done = {(d["patient"], d["source"], d.get("model"), d.get("prompt_version"))
            for f in glob.glob("drive_sync/cases/reports_*_*.jsonl") for d in map(json.loads, open(f))}
    rows = [r for r in rows if not any(k[:3] == (r["patient"], r.get("source", "review"), MODELS[model]) and (pv is None or k[3] == pv)
                                       for k in done)]  # resume: never generate (or pay for) a report twice
    return kind, [build_job(r, kind, prompt, arm) for r in rows]


def generate(repo: str, jobs: list[dict], cache_dir: str | None = None) -> list[dict]:
    """Load the model once per process and generate one report per job on the available GPU.

    Args:
        repo: Hugging Face repo id (see ``MODELS``).
        jobs: rows from ``build_job``; image contents may carry "image_b64" (PNG) instead of a PIL image.
        cache_dir: Hugging Face cache directory (a Modal volume, a Drive folder, or None for the default cache).
    Returns:
        One output row per job with the report text, model revision and timing.
    Raises:
        RuntimeError: if no CUDA GPU is available.
    """
    import torch
    from PIL import Image
    from huggingface_hub import model_info
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    if not torch.cuda.is_available():  # CPU decoding of a 4B-26B model is impractically slow
        raise RuntimeError("MedGemma needs a CUDA GPU (24 GB for 4b, 80 GB for 26b)")
    torch.manual_seed(42)  # determinism (AGENTS.md rule 7); greedy decoding makes sampling moot anyway
    first = repo not in _LOADED  # only the first call pays download + load
    if first:
        t_load = time.time()
        rev = model_info(repo).sha  # exact weights revision, recorded per row
        proc = AutoProcessor.from_pretrained(repo, revision=rev, cache_dir=cache_dir)
        model = AutoModelForMultimodalLM.from_pretrained(repo, revision=rev, dtype=torch.bfloat16, device_map="auto",
                                                         cache_dir=cache_dir)
        _LOADED[repo] = (proc, model, rev, round(time.time() - t_load, 1))
        log.info("loaded %s rev %s in %.0f s", repo, rev[:8], time.time() - t_load)
    proc, model, rev, load_s = _LOADED[repo]
    out = []
    for r in jobs:
        t0 = time.time()
        msgs = [{**m, "content": [({"type": "image", "image": Image.open(io.BytesIO(base64.b64decode(c["image_b64"]))).convert("RGB")}
                                   if c["type"] == "image" and "image_b64" in c else c) for c in m["content"]]}
                for m in r["messages"]]  # decode base64 images to PIL as the processor expects
        inputs = proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt",
                                          add_generation_prompt=True, enable_thinking=False).to(model.device)
        with torch.inference_mode():
            gen = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)  # greedy
        text = proc.decode(gen[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()  # new tokens only
        out.append({"patient": r["patient"], "source": r["source"], "model": repo, "revision": rev,
                    "prompt_version": r["prompt_version"], "arm": r["arm"], "report": text,
                    "gen_seconds": round(time.time() - t0, 1), "n_new_tokens": int(gen.shape[-1] - inputs["input_ids"].shape[-1]),
                    "load_seconds": load_s if (first and not out) else 0.0})  # load time counted once
        log.info("%s %s %s: %d chars", r["patient"], r["source"], r["arm"], len(text))
    return out
