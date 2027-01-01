#!/bin/bash
# job.sh <name> : builds one small creature (or a swarm film), renders into /tmp/out. Pattern and outline come from the CC0 photographs in beasts/.
set -uo pipefail
cd "$(dirname "$0")/.."; bash setup/run.sh small/build.py -- "$1" > /tmp/b.log 2>&1; r=$?
mkdir -p /tmp/out; cp -r small/out/. /tmp/out/ 2>/dev/null
grep -E '^(INFO \{|DONE)' /tmp/b.log
if [ $r != 0 ] || ! grep -q '^DONE' /tmp/b.log; then echo "::error::exit $r: $(grep -vE '^(Fra:|Saved|Time:| Time:)' /tmp/b.log | tail -14 | cut -c1-200 | awk '{printf "%s%%0A", $0}')"; exit 1; fi
