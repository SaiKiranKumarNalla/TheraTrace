#!/bin/bash
# Live status of Colab session petct-infer every 120 s -> logs/live_status.md.
# FAILURE (session absent, or 3 failed probes) -> stop all GPU sessions, write PAUSED flag, exit. Rule from user 2026-11-30.
cd ~/Projects/petct-numfact; S=petct-infer; fails=0
while [ ! -f logs/WATCHDOG_STOP ]; do
  ses=$(colab-main sessions 2>&1 | grep -v '^\[colab\]')
  if ! echo "$ses" | grep -q "\[$S\]"; then state=ABSENT; else state=up; fi
  probe=""; for i in 1 2 3; do probe=$(colab-main exec -s $S --timeout 60 -f logs/vm/heartbeat.py 2>&1 | grep -v '^\[colab\]' | tail -1); echo "$probe" | grep -q "free" && break; probe=""; sleep 20; done
  [ -z "$probe" ] && fails=$((fails+1)) || fails=0
  echo "$(date '+%F %T') | $state | fails=$fails | $probe" >> logs/live_status.md
  if [ "$state" = ABSENT ] || [ $fails -ge 3 ]; then
    echo "$ses" | grep -E 'L4|T4|A100|H100|G4' | sed -E 's/^\[([^]]+)\].*/\1/' | while read n; do colab-main stop -s "$n" >> logs/live_status.md 2>&1; done
    msg="$(date '+%F %T') FAILURE ($state, fails=$fails): GPUs stopped, run PAUSED until user returns"
    echo "$msg" >> logs/live_status.md; printf "\n## Watchdog\n- %s\n" "$msg" >> ERRORS.md; touch logs/PAUSED; exit 1
  fi
  if echo "$probe" | grep -qE "ALL_DONE\", \"scans_done\": [1-9]"; then colab-main stop -s $S >> logs/live_status.md 2>&1; echo "$(date '+%F %T') ALL_DONE: session stopped" >> logs/live_status.md; exit 0; fi
  [ "$1" = "--once" ] && exit 0; sleep 120
done
