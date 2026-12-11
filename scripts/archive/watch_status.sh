#!/bin/zsh
# Writes logs/STATUS.md every 5 min so any agent (Claude, Gemini, Mistral Vibe) or the user can read job state.
# Start: nohup scripts/watch_status.sh >/dev/null 2>&1 &    Stop: pkill -f watch_status.sh
cd ~/Projects/petct-numfact || exit 1
K=.venv/bin/kaggle
while true; do
  {
    echo "# Job status ($(date '+%Y-%m-%d %H:%M'))"
    echo "- Kaggle radiomics: $($K kernels status saikirankumarnalla/petct-stdmask-radiomics 2>&1 | tail -1)"
    echo "- No-extra ablation rows: $(( $(wc -l < drive_sync/eval/discordance_noextra.csv) - 1 ))/100"
    echo "- seg2d-lab tests (last run): $(tail -1 ~/Projects/seg2d-lab/logs/pytest_last.txt 2>/dev/null || echo 'not run yet')"
  } > logs/STATUS.md
  sleep 300
done
