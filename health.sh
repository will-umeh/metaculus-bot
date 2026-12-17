#!/usr/bin/env bash
# Health check for the restart routine. Exit 0 = healthy, 1 = unhealthy (restart with ./start_bot.sh).
# Healthy = loop pid alive AND heartbeat updated within MAX_AGE seconds (default 300).
cd "$(dirname "$0")"
MAX_AGE="${MAX_AGE:-300}"
pid=$(cat logs/loop.pid 2>/dev/null)
alive=no
if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && tr '\0' ' ' < /proc/$pid/cmdline | grep -q loop.sh; then alive=yes; fi
if [ -f logs/heartbeat ]; then
  hb=$(cut -d' ' -f1 logs/heartbeat); age=$(( $(date +%s) - hb ))
else
  age=999999
fi
echo "loop_alive=$alive pid=${pid:-none} heartbeat_age_s=$age $(cat logs/heartbeat 2>/dev/null)"
if [ "$alive" = yes ] && [ "$age" -le "$MAX_AGE" ]; then echo HEALTHY; exit 0; else echo UNHEALTHY; exit 1; fi
