#!/bin/bash
# job.sh <name> : builds one small creature (or a swarm film), renders into /tmp/out. Pattern and outline come from the CC0 photographs in beasts/.
set -euo pipefail
cd "$(dirname "$0")/.."; bash setup/run.sh small/build.py -- "$1" > /tmp/b.log 2>&1 || { tail -30 /tmp/b.log; exit 1; }
grep -E '^(INFO \{|DONE)' /tmp/b.log
for d in small/out/film_*; do [ -d "$d" ] || continue; n=${d##*film_}; ffmpeg -y -v error -framerate 30 -i "$d/%03d.png" -pix_fmt yuv420p -crf 19 "small/out/$n.mp4"; rm -r "$d"; done
mkdir -p /tmp/out; cp -r small/out/. /tmp/out/
