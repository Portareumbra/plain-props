# bash tour/job.sh build|shot <number> <views> : one machine of the tournament. Everything for the sheet goes to /tmp/up
set -u; mode=$1; n=$2; views=$3; up=/tmp/up; out=/tmp/out; mkdir -p $up $out
start=$(cat /tmp/start); draw=0; ok=false
note(){ printf '{"job_start":%s,"draw_start":%s,"end":%s,"peak_gb":%s,"ok":%s}\n' "$start" "$draw" "$(date +%s)" "${peak:-0}" "$ok" > $up/info.json; }
trap 'note; if [ $ok != true ]; then tail -40 /tmp/log.txt > $up/log.txt; cat $up/log.txt; fi' EXIT
python3 -c "import json,sys; r=json.load(open('tour/run.txt')); q=r['quality']; v=[x for x in r['versions'] if x['n']==$n][0]; json.dump(v,open('/tmp/out/genes.json','w')); open('/tmp/q','w').write('export RES=%d RAYS=%d' % (q['res'],q['rays']))" || exit 1
. /tmp/q; lim=25m; [ $RES -lt 2000 ] || lim=100m; export THREADS=4; draw=$(date +%s)
if [ $mode = build ]; then
  timeout $lim /usr/bin/time -o /tmp/mem1 -f %M /tmp/np/bin/python tour/shape.py $out/genes.json $out /tmp/scans > /tmp/log.txt 2>&1 || exit 1
fi
timeout $lim /usr/bin/time -o /tmp/mem2 -f %M bash setup/run.sh tour/scene.py -- $out /tmp/scans $mode "$views" >> /tmp/log.txt 2>&1 || { peak=0; exit 1; }
peak=$(cat /tmp/mem1 /tmp/mem2 2>/dev/null | sort -n | tail -1 | awk '{printf "%.1f", $1/1048576}')
grep '^\[\|^MESH\|^PICTURE\|^GLB' /tmp/log.txt
for v in ${views//,/ }; do cp $out/r_$v.png $up/ || exit 1; done
if [ $mode = build ] && [ -f $out/piece.glb ]; then split -b 90M -d $out/piece.glb $up/v$n.glb.; fi
ok=true
