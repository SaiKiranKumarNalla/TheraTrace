# Using TheraTrace

All steps run from the repository folder through one command: `python theratrace.py <stage> [options]`.
Settings (paths, harmonisation, registration margin, QC thresholds, seed) are in `configs/pipeline.yaml`.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # CPU steps
pip install -r requirements-gpu.txt      # GPU machine only: segment, review-local
python theratrace.py test                # unit tests on synthetic data, no downloads
```

## Data and models

| Item | Source | Notes |
|---|---|---|
| DEEP-PSMA (100 patients, PSMA + FDG PET/CT) | Zenodo, doi:10.5281/zenodo.15281784 | CC BY-NC 4.0; CPU steps stream it, nothing is stored |
| LesionTracer weights | Zenodo record 14007247 | needed for `segment` |
| MedGemma 2 (4B or 26B) | Hugging Face (gated) | `huggingface-cli login` before `review-local` |

## Stages

| # | Stage | Command | Reads | Writes | Hardware |
|---|---|---|---|---|---|
| 1 | segment | `python theratrace.py segment --data-dir DATA --model-dir WEIGHTS --out-dir preds/` | DEEP-PSMA, weights | `preds/<patient>_<tracer>.nii.gz` | GPU, about 100 s per scan on an NVIDIA L4 |
| 2 | measure | `PETCT_PRED_DIR=preds/ python theratrace.py measure` | Zenodo, predictions | `drive_sync/eval/discordance.csv` | CPU, internet |
| 3 | lesions | `PETCT_PRED_DIR=preds/ python theratrace.py lesions` | as above | `drive_sync/eval/lesion_level.csv` | CPU, internet |
| 4 | anatomy | `PETCT_PRED_DIR=preds/ python theratrace.py anatomy` | as above | organ and unexplained-uptake tables | CPU, internet |
| 5 | decide | `python theratrace.py decide` | step 2–4 outputs | `drive_sync/cases/pipeline.jsonl`, `qc_arms.jsonl` | CPU |
| 6a | review-local | `python theratrace.py review-local --model 26b` | `qc_arms.jsonl` | `drive_sync/cases/reports_qcarms_26b.jsonl` | GPU: 24 GB (4b) or 80 GB (26b) |
| 6b | review | `python theratrace.py review --model 26b` | as above | as above | Modal cloud (used for the paper) |
| 7 | evaluate | `python theratrace.py evaluate` | all of the above | `docs/*.md`, `docs/*.csv` | CPU |
| 8 | figures | `python theratrace.py figures` | `docs/`, `drive_sync/` | figure PNGs | CPU |

## Notes

- Every stage resumes where it stopped. The MedGemma stages never regenerate an existing report.
- Without `PETCT_PRED_DIR`, steps 2–4 read the predictions of the published run from Google Drive via `rclone`.
- Published results: LesionTracer on Google Colab (NVIDIA L4); MedGemma on Modal (NVIDIA A100 80 GB); all else on CPU.
- `scripts/radiomics/` holds a side analysis that is not part of the pipeline or the paper.
