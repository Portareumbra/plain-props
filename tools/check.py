"""check.py - may everything here be public? python tools/check.py [--words FILE] [--history]
Fails on any file that is not on the list below, on keys, mail addresses, private paths and computer addresses, and on every word of FILE (one a line).
--history also looks through every version in git: file names, contents, authors and messages."""
import os, re, sys, subprocess
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAMILIES = 'baskets beehives buckets crates fences jars ladders lamps mushrooms ropes seats sheaves stones woodpiles'.split()
PIECES = 'onion apple pomegranate fig pear quince garlic turnip egg melon cheese sack crate bucket stool bench ladder fence block hive basket creel tray mat jar jug bowl tiles coil rack hammer axe hoe rake saw tongs wheel cart barrow stall table shelf door shutter broom waterjar welljar needle distaff spindle beater knife mallet cup dish torch loaf amphora lamp mortar shovel fork yoke trough trap chest post cot ladle weights floats tablet sieve pot planks gangplank mooring poles woodpile stump drywall paving kerb boulder step sill wellring'
ALLOWED = {'README.md', '.gitattributes', '.gitignore', '.github/workflows/families.yml', '.github/workflows/fine.yml', '.github/workflows/trial.yml', '.github/workflows/split.yml', 'fine/split.txt', 'fine/trial.txt', 'fine/order.txt', 'fine/sources.json', 'families/order.txt', 'setup/install.sh', 'setup/run.sh', 'setup/requirements.txt', '.github/workflows/mooring.yml', 'mooring/run.txt', 'mooring/shape.py', 'mooring/rope.txt', 'mooring/maps.py', 'mooring/scene.py', 'mooring/sources.json', '.github/workflows/tour.yml', 'tour/run.txt', 'tour/shape.py', 'tour/scene.py', 'tour/sheet.py', 'tour/sources.json', 'tour/job.sh', '.github/workflows/carve.yml', 'carve/run.txt', 'carve/job.sh'} \
    | {f'fine/{p}.{e}' for p in PIECES.split() for e in ('py', 'md')} | {f'tools/{t}.py' for t in 'check collect family fine gate goods more parts plan scans shapes split stone trial'.split()} | {f'families/{f}/{n}' for f in FAMILIES for n in ('build.py', 'family.json')}
MAIL_OK = rb'(?:users\.noreply\.github\.com|noreply@anthropic\.com)'
K = {'key': rb'PRIVATE[ ]KEY-----|\bsk-[\w-]{20}|\bAIza[\w-]{30}|\bAQ\.[\w-]{30}|\bhf_[A-Za-z0-9]{25}|\bgh[pousr]_\w{30}|\bgithub_pat_\w{20}|\bAKIA[A-Z0-9]{16}|\bxai-\w{20}|(?i:password|passwd|secret|token|api_?key)\s*[:=]\s*["\'][^"\'\s]{8,}',
     'mail address': rb'[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}',
     'private path': rb'(?i)(?<![A-Za-z])[A-Z]:[\\/]+\w|/home/\w+/|/Users/\w+/|\\\\\w+\\\w',
     'computer address': rb'(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])|https?://(?!github\.com|docs\.github\.com|pypi\.org|polyhaven\.com/|dl\.polyhaven\.org/|ambientcg\.com/)[\w.-]+'}
a = sys.argv[1:]; bad = []; seen = 0; words = None
if '--words' in a:
    L = [w.strip() for w in open(a[a.index('--words')+1], encoding='utf8') if w.strip() and not w.startswith('#')]
    if not L: sys.exit('CHECK: the list of words is empty')
    words = re.compile('|'.join(r'(?<![a-z])'+re.escape(w.lower())+r'(?![a-z])' if len(w) < 6 else re.escape(w.lower()) for w in L))
def look(where, data, name=None):
    global seen
    seen += 1
    if name is not None and name not in ALLOWED: bad.append((where, 'not on the list', name))
    if b'\0' in data: bad.append((where, 'not a text file', '')); return
    if len(data) > 60000: bad.append((where, 'larger than 60 kB', ''))
    for k, r in K.items():
        for m in re.finditer(r, data):
            if k == 'mail address' and re.search(MAIL_OK, m[0]): continue
            bad.append((where, k, m[0][:12].decode('latin1')+'...'))
    if words:
        for m in words.finditer((where+'\n').lower()+data.decode('utf8', 'replace').lower()): bad.append((where, 'private word', m[0]))
def git(*c, **k): return subprocess.run(['git', '-C', R, *c], capture_output=True, check=True, **k).stdout
for d, sub, fs in os.walk(R):
    if '.git' in sub: sub.remove('.git')
    for f in fs:
        p = os.path.join(d, f); n = os.path.relpath(p, R).replace('\\', '/')
        if '__pycache__' in n.split('/') and git('ls-files', '--', n) == b'': continue
        if os.path.islink(p): bad.append((n, 'is a link', '')); continue
        look(n, open(p, 'rb').read(), n)
files = seen
if '--history' in a:
    C = git('rev-list', '--all').decode().split()
    if not C: bad.append(('history', 'no commits found', ''))
    # every blob is fetched once, by one git process; look() still runs for every commit and path, in the same order
    T = {c: [(m.split()[2].decode(), n.decode('utf8', 'replace')) for m, n in (l.split(b'\t', 1) for l in git('ls-tree', '-r', '-z', c).split(b'\0') if l)] for c in C}
    ids = list(dict.fromkeys(i for c in C for i, n in T[c])); B = {}; q = 0
    out = git('cat-file', '--batch', input=''.join(i+'\n' for i in ids).encode()) if ids else b''
    for i in ids:
        e = out.index(b'\n', q); head = out[q:e].split()
        if len(head) != 3 or head[0].decode() != i or head[1] != b'blob': sys.exit('CHECK: git did not give a file of the history')
        q = e+1+int(head[2]); B[i] = out[e+1:q]
        if len(B[i]) != int(head[2]) or out[q:q+1] != b'\n': sys.exit('CHECK: git gave a file cut short')
        q += 1
    for c in C:
        look('commit '+c[:8], git('cat-file', 'commit', c))
        for i, n in T[c]: look(f'{c[:8]}:{n}', B[i], n)
    for t in git('for-each-ref', '--format=%(refname) %(objecttype)').decode().splitlines(): look('ref '+t, git('cat-file', '-p', t.split()[0]))
    print(f'CHECK: {len(C)} commits looked through')
for b in bad: print('CHECK fault:', *b)
print(f'CHECK {"FAIL, "+str(len(bad))+" faults" if bad else "PASS"}: {files} files, {len(ALLOWED)} on the list, {seen} texts read'+('' if words else ', no list of words'))
sys.exit(1 if bad else 0)
