#!/bin/bash
# job.sh <name> : builds one small creature, renders its pictures and film frames into /tmp/out. Everything is painted by code.
set -euo pipefail
cd "$(dirname "$0")/.."; bash setup/run.sh small/build.py -- "$1" > /tmp/b.log 2>&1 || { tail -30 /tmp/b.log; exit 1; }
grep -E '^(INFO \{|DONE)' /tmp/b.log; mkdir -p /tmp/out; cp -r small/out/. /tmp/out/
