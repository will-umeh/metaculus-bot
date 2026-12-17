#!/usr/bin/env bash
# ./start_bot.sh        -> ensure the loop is running (restarts it if dead or heartbeat stale)
# ./start_bot.sh test   -> one run against the Bot Testing Area
# Needs METACULUS_TOKEN + OPENROUTER_API_KEY in env or .env
cd "$(dirname "$0")"
mkdir -p logs
if [ "${1:-}" = "test" ]; then ./run_once.sh test_questions; tail -n 40 "logs/run-$(date +%F).log"; exit; fi
if ./health.sh >/dev/null 2>&1; then echo "loop already running and healthy"; ./health.sh; exit 0; fi
# Stop any stale/stuck loop and its children before starting fresh
old=$(cat logs/loop.pid 2>/dev/null)
for p in $(pgrep -f "$PWD/loop.sh") $old; do
  [ "$p" = "$$" ] && continue
  pkill -TERM -P "$p" 2>/dev/null; kill -TERM "$p" 2>/dev/null
done
sleep 1
for p in $(pgrep -f "$PWD/loop.sh"); do kill -KILL "$p" 2>/dev/null; done
setsid nohup "$PWD/loop.sh" >> logs/loop.log 2>&1 < /dev/null &
sleep 3
./health.sh && echo "loop started (every 20 min, wall-clock, wake-aware)"
