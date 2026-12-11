#!/usr/bin/env bash
# Pull Colab outputs from Google Drive to the Mac. NEVER pulls raw imaging (AGENTS.md rule 6).
# Usage: scripts/pipeline/sync_from_drive.sh [--dry-run]
set -euo pipefail                                   # stop on any error / unset variable
REPO="$(cd "$(dirname "$0")/../.." && pwd)"         # repo root (this script lives in scripts/pipeline/)
SRC="gdrive:autopet_project"                         # Drive folder written by the notebooks
DST="$REPO/drive_sync"                               # local mirror (git-ignored)
mkdir -p "$DST"
# Colab saves edited notebooks under "Colab Notebooks"; keep only this project's
rclone copy "gdrive:Colab Notebooks" "$DST/colab_notebooks" --include "phase*.ipynb" "$@"
# Weights, metrics, tables and logs only; raw NIfTI and the 120 GB zip are excluded
rclone copy "$SRC" "$DST" \
  --exclude "raw/**" --exclude "*.zip" --exclude "*.nii.gz" --exclude "*.nii" \
  --include "*.safetensors" --include "*.pt" --include "*.pth" --include "*.bin" \
  --include "adapter_config.json" --include "*.json" --include "*.csv" \
  --include "*.parquet" --include "*.log" --include "*.jsonl" --include "*.png" --include "*.md" \
  --max-size 5G --progress "$@"                     # safety cap: one file larger than 5 GB is skipped
echo "Synced to $DST at $(date -u +%FT%TZ)" | tee -a "$REPO/logs/sync.log"
