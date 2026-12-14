#!/usr/bin/env bash
# One forecasting pass over live tournaments (fall-futureeval-2026 + minibench).
# Safe to call repeatedly: flock prevents overlap; bot skips already-forecast questions.
set -u
cd "$(dirname "$0")"
mkdir -p logs
[ -f .env ] && set -a && . ./.env && set +a
if [ -z "${METACULUS_TOKEN:-}" ] || [ -z "${OPENROUTER_API_KEY:-}" ]; then
  echo "$(date -Is) missing METACULUS_TOKEN or OPENROUTER_API_KEY - skipping" >> logs/loop.log; exit 2
fi
MODE="${1:-tournament}"
exec 9>logs/.lock
flock -n 9 || { echo "$(date -Is) previous run still going - skipping" >> logs/loop.log; exit 0; }
echo "$(date -Is) run start mode=$MODE" >> logs/loop.log
timeout 1500 uv run python main.py --mode "$MODE" >> "logs/run-$(date +%F).log" 2>&1
echo "$(date -Is) run end mode=$MODE exit=$?" >> logs/loop.log
