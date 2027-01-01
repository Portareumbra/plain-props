#!/bin/bash
# job.sh tools : Bloodlathe (MIT, github.com/Sstobo/bloodlathe) at one pinned commit, its compiler checked against the sums in that commit, its tools built
# job.sh try '{"n":"a","figure":"brass-robot","stage":"quick","spin":"","eyes":{},"glb":1}' : one figure, measured; all that is kept goes to /tmp/up
# No drawing is ever ordered here: no image maker, no account, nothing is pushed.
set -euo pipefail
PIN=54dc593ce402ed664988598b42ef753928c9fa97; T=/tmp/tk; ME="$(cd "$(dirname "$0")" && pwd)"
export NOOPEN=1 PATH="$HOME/.blood/bin:$PATH"
for v in 24 22; do d=$(ls -d "${RUNNER_TOOL_CACHE:-/opt/hostedtoolcache}"/node/$v.*/x64/bin 2>/dev/null | tail -1 || true); [ -z "$d" ] || { export PATH="$d:$PATH"; break; }; done
tools() {
  if [ ! -f $T/ready ]; then
    rm -rf $T; git init -q $T; cd $T; git fetch -q --depth 1 https://github.com/Sstobo/bloodlathe $PIN; git checkout -q --detach FETCH_HEAD
    ./bloodlathe setup
    for t in spin:spin weigh:weight perform-tool:perform light:light loose:loose arms:arms wear:wear close:close stuff:stuff explode:explode kit:kit wings:wings fourarms:fourarms; do tools/turn blood build "studio/bloodlathe/${t#*:}" -o "out/${t%%:*}"; done
    touch ready
  fi
  cd $T; [ "$(git rev-parse HEAD)" = $PIN ]; [ -z "$(git remote)" ]; git diff --quiet; echo "toolkit $PIN, node $(node -v), $(blood --version), $(clang --version | head -1)"
}
try() {
  n=$(jq -r .n <<<"$1"); fig=$(jq -r .figure <<<"$1"); stage=$(jq -r .stage <<<"$1"); up=/tmp/up/$n; mkdir -p "$up"
  [[ "$n" =~ ^[a-z0-9-]+$ && "$fig" =~ ^[a-z0-9-]+$ && "$stage" =~ ^(quick|careful)$ ]]
  cd $T; me=studio/creatures/$fig; mkdir -p studio/creatures; rm -rf "$me"
  own="$ME/../beasts/$fig"
  if [ -d "$own" ]; then
    # our own figure: one try may take another head sheet, move the shoulders out, or hold the arms differently
    jq -e '(.head // "b"|test("^[a-z]$")) and (.wide // 0|type=="number" and . >= 0 and . <= 20) and (.arm // -74|type=="number") and (.arms // "man"|test("^[a-z0-9= .]+$")) and (.thick // 1|type=="number" and . >= 1 and . <= 1.6) and (.stance // 0|type=="number" and . >= 0 and . <= 20) and (.curl // 0|type=="number")' <<<"$1" >/dev/null
    cp -r "$own" "$me"; rm -f "$me/allow.txt"
    python3 -m venv /tmp/np && /tmp/np/bin/pip install -q pillow numpy
    /tmp/np/bin/python "$ME/../beasts/prep.py" "$me" "$1"
  else cp -r "examples/$fig" "$me"; fi
  jq . <<<"$1" > "$up/order.json"
  node -e 'const f=require("fs"),[,o,d]=process.argv,a=JSON.parse(o),w=(p,x)=>f.writeFileSync(p,JSON.stringify(x,null,2)+"\n"),r=p=>JSON.parse(f.readFileSync(p));
    if(a.spin){const b=r(d+"/brief.json");b.spin=a.spin;w(d+"/brief.json",b)}
    if(a.eyes&&Object.keys(a.eyes).length){const p=d+"/source/eyes.json";w(p,{...(f.existsSync(p)?r(p):{}),...a.eyes})}' "$1" "$me"
  { echo "$(nproc) processors, $(awk '/model name/{$1=$2=$3="";print;exit}' /proc/cpuinfo)"; free -m; } > "$up/machine.txt"
  ( while sleep 2; do awk -v t="$(date +%s)" '/MemAvailable/{a=$2}/MemTotal/{m=$2}END{printf "%s %d ",t,(m-a)/1024}' /proc/meminfo; head -1 /proc/stat | awk '{print $2+$3+$4,$5+$6}'; done ) > /tmp/load.txt & s=$!
  a=$(date +%s); c=0
  if [ "$stage" = quick ]; then ./bloodlathe build "$fig" > /tmp/build.log 2>&1 || c=$?; else
    # careful: only with every drawing there, or it would stop and ask for them
    left=$(node studio/bloodlathe/skill/scripts/sheets.mjs "$me" all --dry | sed -n 's/^== \([^ ]*\) .*/\1/p'); [ -z "$left" ] || { echo "drawings missing: $left"; c=9; }
    [ $c = 9 ] || ./bloodlathe better "$fig" > /tmp/build.log 2>&1 || c=$?
  fi
  b=$(date +%s); kill $s || true; cat /tmp/build.log 2>/dev/null | tail -60 | tee "$up/log.txt"
  o=out/figure/$fig; for f in result.json report.txt seen.txt times.txt; do [ ! -f "$o/$f" ] || cp "$o/$f" "$up/"; done
  bones=false; [ ! -f "$o/$fig.glb" ] || ! grep -aq '"skins"' "$o/$fig.glb" || bones=true
  awk -v s=$((b-a)) -v c=$c -v n="$n" -v st="$stage" -v bo=$bones 'NR==1{u=$3;i=$4}{if($2>m)m=$2;U=$3;I=$4}END{d=U-u+I-i; printf "{\"n\":\"%s\",\"stage\":\"%s\",\"code\":%d,\"bones\":%s,\"seconds\":%d,\"started\":%d,\"ended\":%d,\"peak_mb\":%d,\"processor_percent\":%d}\n",n,st,c,bo,s,'$a','$b',m,d?100*(U-u)/d:0}' /tmp/load.txt | tee "$up/measured.json"
  if [ "$(jq -r '.glb // 0' <<<"$1")" = 1 ]; then for f in "$o/$fig.glb" "$o/$fig-full.glb"; do [ ! -f "$f" ] || cp "$f" "$up/"; done; fi
  [ -x /tmp/np/bin/python ] || { python3 -m venv /tmp/np && /tmp/np/bin/pip install -q pillow; }
  for f in "$o"/*-beside.png "$o"/eyes-close.png "$o"/head-painted.png "$o"/materials-seen.png "$o"/gear-seen.png; do [ ! -f "$f" ] || /tmp/np/bin/python -c 'import sys; from PIL import Image; i=Image.open(sys.argv[1]).convert("RGB"); i.thumbnail((3600,3600)); i.save(sys.argv[2],quality=88)' "$f" "$up/$(basename "$f" .png).jpg"; done
  if [ -d "$own" ]; then
    [ ! -f "$o/spin.log" ] || cp "$o/spin.log" "$up/"
    if [ -f "$o/$fig.glb" ]; then
      # pictures of the finished figure as it stands; a failure here does not lose the model
      { bash "$ME/../setup/install.sh" && "${PROPS_VENV:-$HOME/.plain-props-venv}/bin/python" "$ME/../beasts/look.py" "$o/$fig.glb" "$up"; } > /tmp/look.log 2>&1 || true
      tail -8 /tmp/look.log > "$up/look.log"
    fi
  fi
  cp LICENSE "$up/LICENSE-bloodlathe.txt"
  [ -f "$o/$fig.glb" ] && [ $bones = true ]
}
do=$1; shift; "$do" "$@"
