#!/bin/zsh
# The whole chain in order, then the evaluation (user decision 2026-12-08: the chain runs first, the expert comparison after).
#   1. build_pipeline.py  expert-free: model outlines -> QC flags (incl. unexplained uptake if computed) -> rules 2.1
#   2. eval_qc.py         expert comparison of every pipeline variant (V0..V6) -> docs/eval_qc.{md,csv}
#   3. render_reports.py  per-patient documents: A pipeline, B comparison, C earlier reports
# MedGemma reports (Modal) are generated separately and passed in: REPORTS="file1.jsonl file2.jsonl" scripts/pipeline/run_pipeline.sh
set -e
cd "$(dirname "$0")/../.."  # repository root (this script lives in scripts/pipeline/)
PY=.venv/bin/python
R=(${=REPORTS:-$(ls drive_sync/cases/reports_*.jsonl 2>/dev/null)})
$PY scripts/pipeline/build_pipeline.py
$PY scripts/evaluation/eval_qc.py --reports $R | head -3
$PY scripts/figures/render_reports.py --reports $R
