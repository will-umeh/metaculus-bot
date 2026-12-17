#!/usr/bin/env bash
# One forecasting pass over live tournaments (fall-futureeval-2026 + minibench).
# Safe to call repeatedly: flock prevents overlap; bot skips already-forecast questions.
# Whole run (including child processes) is hard-killed after RUN_TIMEOUT seconds (default 1200).
set -u
cd "$(dirname "$0")"
mkdir -p logs
[ -f .env ] && set -a && . ./.env && set +a
MODE="${1:-tournament}"
if [ -z "${METACULUS_TOKEN:-}" ] || [ -z "${OPENROUTER_API_KEY:-}" ]; then
  echo "$(date -Is) missing METACULUS_TOKEN or OPENROUTER_API_KEY - skipping" >> logs/loop.log; exit 2
fi
exec 9>logs/.lock
flock -n 9 || { echo "$(date -Is) previous run still going - skipping" >> logs/loop.log; exit 0; }
echo "$(date -Is) run start mode=$MODE" >> logs/loop.log
# --kill-after sends SIGKILL 60s after SIGTERM; running under setsid puts the run in its own
# process group so we can also kill any grandchildren that ignore SIGTERM.
RUN_TIMEOUT="${RUN_TIMEOUT:-1200}"
setsid timeout --kill-after=60 "$RUN_TIMEOUT" uv run python main.py --mode "$MODE" >> "logs/run-$(date +%F).log" 2>&1 9>&- &
run_pid=$!
wait $run_pid; rc=$?
# Clean up anything left in that process group (pgid == run_pid because of setsid)
pkill -KILL -g "$run_pid" 2>/dev/null
if [ $rc -eq 124 ] || [ $rc -eq 137 ]; then
  echo "$(date -Is) run TIMED OUT after ${RUN_TIMEOUT}s and was killed" >> logs/loop.log
fi
echo "$(date -Is) run end mode=$MODE exit=$rc" >> logs/loop.log
exit $rc
