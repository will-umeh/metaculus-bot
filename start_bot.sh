#!/usr/bin/env bash
# One command to go live: ./start_bot.sh   (needs METACULUS_TOKEN + OPENROUTER_API_KEY in env or .env)
# ./start_bot.sh test  -> one run against the Bot Testing Area first
cd "$(dirname "$0")"
mkdir -p logs
if [ "${1:-}" = "test" ]; then ./run_once.sh test_questions; tail -n 40 "logs/run-$(date +%F).log"; exit; fi
if pgrep -f "$PWD/loop.sh" >/dev/null; then echo "loop already running"; exit 0; fi
setsid nohup "$PWD/loop.sh" >> logs/loop.log 2>&1 < /dev/null &
sleep 1; pgrep -f "$PWD/loop.sh" >/dev/null && echo "loop started (every 20 min)"
