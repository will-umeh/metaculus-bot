#!/usr/bin/env bash
pkill -f "$(cd "$(dirname "$0")" && pwd)/loop.sh" && echo stopped || echo "not running"
