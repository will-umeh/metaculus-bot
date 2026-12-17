#!/usr/bin/env bash
cd "$(dirname "$0")"
pid=$(cat logs/loop.pid 2>/dev/null)
found=0
for p in $(pgrep -f "$PWD/loop.sh") $pid; do
  kill -TERM -P "$p" 2>/dev/null; kill -TERM "$p" 2>/dev/null && found=1
done
[ $found = 1 ] && echo stopped || echo "not running"
