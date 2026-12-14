#!/usr/bin/env bash
# Runs run_once.sh every 20 minutes (start-to-start) forever. Started by start_bot.sh.
cd "$(dirname "$0")"
mkdir -p logs
while true; do
  start=$(date +%s)
  ./run_once.sh tournament
  elapsed=$(( $(date +%s) - start ))
  sleep_for=$(( 1200 - elapsed )); [ $sleep_for -lt 60 ] && sleep_for=60
  sleep $sleep_for
done
