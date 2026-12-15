"""TheraTrace command-line entry point: run the study stage by stage.

    python theratrace.py <stage> [extra options passed to the stage's main script]
    python theratrace.py list                    # this help plus the exact commands of every stage

Stages (in order; see docs/USAGE.md for inputs, outputs, run times and resuming):
    segment      LesionTracer masks for every PSMA and FDG scan          GPU (Colab L4 in the paper, or local CUDA)
    measure      expert vs AI measurements and FDG+/PSMA- volume          CPU + internet (streams DEEP-PSMA from Zenodo)
    lesions      lesion-level detection and false-positive analysis       CPU + internet
    anatomy      organ assignment and unexplained-uptake QC inputs        CPU + internet
    decide       eligibility rules (TheraP, VISION, FDG screen) + QC      CPU
    review       MedGemma review/report, cloud backend                    Modal GPU (used in the paper)
    review-local MedGemma review/report, local backend                    local CUDA GPU (24 GB for 4b, 80 GB for 26b)
    evaluate     decision agreement, review triggers, report checking     CPU
    figures      manuscript figures and tables                            CPU
    test         unit tests on synthetic data                             CPU

Settings (paths, harmonisation, registration margin, QC thresholds, seed) are read from configs/pipeline.yaml.
Predictions are read from PETCT_PRED_DIR if set (local folder), otherwise from paths.pred_dir_default in that file
(the Google Drive remote of the published run, via rclone).
"""
from __future__ import annotations

import os  # environment for child processes
import subprocess  # each stage is an existing, separately tested script
import sys  # argv, interpreter

ROOT = os.path.dirname(os.path.abspath(__file__))  # repository root: every stage runs from here
sys.path.insert(0, os.path.join(ROOT, "src"))  # petct package, for the settings below
from petct.config import load_config  # noqa: E402  paths of the MedGemma outputs used by the evaluate stage

PY = sys.executable  # same interpreter (and virtual environment) as the caller
CFG = load_config()  # configs/pipeline.yaml over the published defaults
ARMS = CFG["medgemma"]["reports_arms"]  # MedGemma decision arms M1-M3 (output of the review stage)
REPORTS = CFG["medgemma"]["reports_pipeline"]  # MedGemma full reports, prompt 4.0 (output of the review stage)
P, E, F = "scripts/pipeline", "scripts/evaluation", "scripts/figures"  # stage folders
STAGES: dict[str, tuple[str, list[list[str]]]] = {  # stage -> (description, commands run in order)
    "segment": ("LesionTracer inference (GPU)", [[PY, f"{P}/segment_lesiontracer.py"]]),
    "measure": ("expert vs AI measurements, FDG+/PSMA- volume", [[PY, f"{P}/discordance_local.py"]]),
    "lesions": ("lesion-level detection and false positives", [[PY, f"{P}/lesion_level_eval.py"],
                                                                [PY, f"{P}/lesions_and_regqc.py"]]),
    "anatomy": ("organ assignment and unexplained uptake", [[PY, f"{P}/anatomy_pass.py"], [PY, f"{P}/unexplained_pass.py"]]),
    "decide": ("eligibility rules and QC flags", [[PY, f"{P}/build_pipeline.py"], [PY, f"{P}/build_qc_arms.py", "0"]]),
    "review": ("MedGemma on Modal (cloud GPU)", [["modal", "run", f"{P}/modal_report.py"]]),
    "review-local": ("MedGemma on a local GPU", [[PY, f"{P}/review_local.py"]]),
    "evaluate": ("agreement, review triggers, report checks", [
        [PY, f"{E}/score_eligibility.py"], [PY, f"{E}/score_noextra.py"],
        [PY, f"{E}/eval_qc.py", "--reports", REPORTS],  # the full reports give the MedGemma QC lines of variant V4
        *[[PY, f"{E}/check_reports.py", ARMS, "--arm", m, "--tag", m] for m in ("M1", "M2", "M3")],
        [PY, f"{E}/check_reports.py", REPORTS, "--tag", "pipeline40"],  # full reports -> docs/q2_pipeline40.csv
        [PY, f"{E}/robustness_ci.py"], [PY, f"{E}/registration_sensitivity.py"], [PY, f"{E}/therap_sensitivity.py"],
        [PY, f"{E}/decision_margin.py"], [PY, f"{E}/margin_auc.py"], [PY, f"{E}/flip_analysis.py"], [PY, f"{E}/per_patient_lesions.py"],
        [PY, f"{E}/paper_metrics.py"]]),  # last: every headline number with its 95% CI, from the tables above
    "figures": ("manuscript figures", [[PY, f"{F}/paper_figures.py"]]),
    "test": ("unit tests (synthetic data)", [[PY, "-m", "pytest", "-q"]]),
}


def describe() -> str:
    """Return the module help followed by the exact commands of each stage.

    Returns:
        Text printed by ``python theratrace.py list``.
    """
    lines = [__doc__.rstrip(), "", "Commands per stage:"]
    for name, (desc, cmds) in STAGES.items():
        lines.append(f"  {name}: {desc}")
        lines += ["      " + " ".join("python" if c == PY else c for c in cmd) for cmd in cmds]  # readable, interpreter-free
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    """Run one stage; extra arguments are passed to the stage's last command.

    Args:
        argv: command-line arguments without the program name.
    Returns:
        Exit code of the first failing command, 0 on success, 2 for an unknown stage.
    """
    if not argv or argv[0] in ("-h", "--help", "list"):
        print(describe())  # CLI output, not library logging
        return 0
    stage, extra = argv[0], argv[1:]
    if stage not in STAGES:
        print(f"unknown stage '{stage}'. Stages: {', '.join(STAGES)}")
        return 2
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(["src", "tests", os.environ.get("PYTHONPATH", "")]),
           "MPLBACKEND": "Agg"}  # library on the path; figures render without a display
    cmds = STAGES[stage][1]
    for i, cmd in enumerate(cmds):
        full = cmd + (extra if i == len(cmds) - 1 else [])  # options go to the last (main) command of the stage
        print("$", " ".join(full), flush=True)  # show what runs, so a failing step can be rerun by hand
        rc = subprocess.run(full, env=env, cwd=ROOT).returncode  # scripts use paths relative to the repo root
        if rc:
            return rc  # stop at the first failure
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
