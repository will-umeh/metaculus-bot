#!/usr/bin/env bash
# Forecasting loop: runs run_once.sh every INTERVAL seconds (default 1200 = 20 min), measured on the
# wall clock. Instead of one long sleep it naps in short slices and compares wall time with
# monotonic time, so if the box was paused/suspended/frozen it notices on the first slice after
# waking and runs straight away when a run is due. A watchdog kills a run that overruns.
# Writes logs/heartbeat (epoch, iso time, pid, state) every slice for external health checks.
cd "$(dirname "$0")"
mkdir -p logs
INTERVAL="${INTERVAL:-1200}"
SLICE="${SLICE:-15}"
MAX_RUN="${MAX_RUN:-1500}"      # watchdog: kill a run older than this (run_once also self-limits)
HB=logs/heartbeat
echo $$ > logs/loop.pid

hb() { # state
  local now; now=$(date +%s)
  printf '%s %s pid=%s state=%s last_run_start=%s last_run_end=%s\n' "$now" "$(date -Is)" "$$" "$1" "${last_start:-0}" "${last_end:-0}" > "$HB.tmp" && mv "$HB.tmp" "$HB"
}

last_start=0; last_end=0
prev_wall=$(date +%s); prev_mono=$(cut -d' ' -f1 /proc/uptime)
while true; do
  last_start=$(date +%s)
  hb running
  echo "$(date -Is) loop: starting run" >> logs/loop.log
  ./run_once.sh tournament 9>&- &
  run_pid=$!
  while kill -0 $run_pid 2>/dev/null; do
    sleep 5
    hb running
    if [ $(( $(date +%s) - last_start )) -gt "$MAX_RUN" ]; then
      echo "$(date -Is) loop: watchdog killing run pid $run_pid after >${MAX_RUN}s" >> logs/loop.log
      pkill -KILL -P $run_pid 2>/dev/null; kill -KILL $run_pid 2>/dev/null
      pkill -KILL -f "python main.py --mode tournament" 2>/dev/null
      break
    fi
  done
  wait $run_pid 2>/dev/null
  last_end=$(date +%s)
  prev_wall=$last_end; prev_mono=$(cut -d' ' -f1 /proc/uptime)
  # Wait until INTERVAL wall-clock seconds after the run started, checking often.
  while true; do
    hb sleeping
    sleep "$SLICE" &
    sp=$!; wait $sp
    now=$(date +%s); mono=$(cut -d' ' -f1 /proc/uptime)
    wall_delta=$(( now - prev_wall ))
    mono_delta=$(awk -v a="$mono" -v b="$prev_mono" 'BEGIN{printf "%d", a-b}')
    prev_wall=$now; prev_mono=$mono
    if [ $(( wall_delta - mono_delta )) -gt 60 ]; then
      echo "$(date -Is) loop: detected pause/suspend of ~$(( wall_delta - mono_delta ))s (wall clock jumped)" >> logs/loop.log
    fi
    since=$(( now - last_start ))
    if [ $since -ge "$INTERVAL" ] || [ $since -lt 0 ]; then break; fi
  done
done
