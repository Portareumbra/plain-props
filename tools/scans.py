"""scans.py - brings the CC0 scans of fine/sources.json from their own sites: python tools/scans.py <folder>. A file with another checksum is refused."""
import sys, os, json, hashlib, zipfile, time, urllib.request as u
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.path.abspath(sys.argv[1])
for f in json.load(open(sys.argv[2] if len(sys.argv) > 2 else os.path.join(R, 'fine', 'sources.json'), encoding='utf8'))['files']:
    p = os.path.join(D, f['to']); os.makedirs(os.path.dirname(p), exist_ok=True)
    for n in range(5):
        if os.path.exists(p): break
        try: b = u.urlopen(u.Request(f['url'], headers={'User-Agent': 'plain-props'}), timeout=120).read(); open(p, 'wb').write(b)
        except OSError as x: print('SCANS: again,', f['to'], x, flush=True); time.sleep(15*(n+1))
    if not os.path.exists(p): sys.exit('SCANS: did not come: '+f['to'])
    if hashlib.sha256(open(p, 'rb').read()).hexdigest() != f['sha256']: os.remove(p); sys.exit('SCANS: another file than expected: '+f['to'])
    if 'unpack' in f:
        with zipfile.ZipFile(p) as z:
            for n in f['unpack']: open(os.path.join(os.path.dirname(p), os.path.basename(n)), 'wb').write(z.read(n))
    print('SCANS:', f['to'], flush=True)
