"""scans.py - brings the CC0 scans of fine/sources.json from their own sites: python tools/scans.py <folder>. A file with another checksum is refused."""
import sys, os, json, hashlib, zipfile, urllib.request as u
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.path.abspath(sys.argv[1])
for f in json.load(open(os.path.join(R, 'fine', 'sources.json'), encoding='utf8'))['files']:
    p = os.path.join(D, f['to']); os.makedirs(os.path.dirname(p), exist_ok=True)
    if not os.path.exists(p): open(p, 'wb').write(u.urlopen(u.Request(f['url'], headers={'User-Agent': 'plain-props'}), timeout=180).read())
    if hashlib.sha256(open(p, 'rb').read()).hexdigest() != f['sha256']: os.remove(p); sys.exit('SCANS: another file than expected: '+f['to'])
    if 'unpack' in f:
        with zipfile.ZipFile(p) as z:
            for n in f['unpack']: open(os.path.join(os.path.dirname(p), os.path.basename(n)), 'wb').write(z.read(n))
    print('SCANS:', f['to'], flush=True)
