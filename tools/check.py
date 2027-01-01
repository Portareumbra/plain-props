"""check.py - may everything here be public? python tools/check.py [--words FILE] [--history]
Fails on any file that is not on the list below, on keys, mail addresses, private paths and computer addresses, and on every word of FILE (one a line).
--history also looks through every version in git: file names, contents, authors and messages."""
import os, re, sys, subprocess, hashlib, struct, zlib
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAMILIES = 'baskets beehives buckets crates fences jars ladders lamps mushrooms ropes seats sheaves stones woodpiles'.split()
PIECES = 'onion apple pomegranate fig pear quince garlic turnip egg melon cheese sack crate bucket stool bench ladder fence block hive basket creel tray mat jar jug bowl tiles coil rack hammer axe hoe rake saw tongs wheel cart barrow stall table shelf door shutter broom waterjar welljar needle distaff spindle beater knife mallet cup dish torch loaf amphora lamp mortar shovel fork yoke trough trap chest post cot ladle weights floats tablet sieve pot planks gangplank mooring poles woodpile stump drywall paving kerb boulder step sill wellring house'
ALLOWED = {'README.md', '.gitattributes', '.gitignore', '.github/workflows/families.yml', '.github/workflows/fine.yml', '.github/workflows/trial.yml', '.github/workflows/split.yml', 'fine/split.txt', 'fine/trial.txt', 'fine/order.txt', 'fine/sources.json', 'families/order.txt', 'setup/install.sh', 'setup/run.sh', 'setup/requirements.txt', '.github/workflows/mooring.yml', 'mooring/run.txt', 'mooring/shape.py', 'mooring/rope.txt', 'mooring/maps.py', 'mooring/scene.py', 'mooring/sources.json', '.github/workflows/tour.yml', 'tour/run.txt', 'tour/shape.py', 'tour/scene.py', 'tour/sheet.py', 'tour/sources.json', 'tour/job.sh', '.github/workflows/carve.yml', 'carve/run.txt', 'carve/job.sh', '.github/workflows/small.yml', 'small/build.py', 'small/job.sh', 'small/order.txt'} \
    | {f'fine/{p}.{e}' for p in PIECES.split() for e in ('py', 'md')} | {f'tools/{t}.py' for t in 'check collect family fine gate goods more parts plan scans shapes split stone trial'.split()} | {f'families/{f}/{n}' for f in FAMILIES for n in ('build.py', 'family.json')}
# Decision of 1 January 2027: drawings of our big creatures may be public too, to be carved on these machines. Only that, and only like this:
# beasts/<figure>/source/<name>.png or .jpg, listed with its SHA-256 in beasts/<figure>/allow.txt (written by hand after looking; lines are never
# removed, the history is read again), at most 4 MB, and nothing in the file but the picture. Every other picture or binary file is refused as before.
ALLOWED |= {'.github/workflows/beasts.yml', 'beasts/run.txt', 'beasts/look.py', 'beasts/prep.py'}
BEAST_TEXT = r'beasts/beast-[a-z0-9]{1,12}/(allow\.txt|brief\.json|character\.json|materials\.json|source/eyes\.json)'
PICTURE = r'(beasts/beast-[a-z0-9]{1,12})/(source/[a-z][a-z-]{0,20}\.(png|jpg))'
def listed(figure):
    p = os.path.join(R, figure, 'allow.txt')
    return {tuple(l.split()) for l in open(p, encoding='utf8') if l.strip() and not l.startswith('#')} if os.path.isfile(p) else set()
def bare(data, kind):
    """is this a picture and nothing else: no camera, author or text data, nothing behind its end"""
    try:
        if kind == 'png':
            if data[:8] != b'\x89PNG\r\n\x1a\n': return False
            i = 8; packed = b''; seen = []
            while i < len(data):
                n, t = struct.unpack('>I4s', data[i:i+8]); body = data[i+8:i+8+n]
                if t not in (b'IHDR', b'PLTE', b'IDAT', b'IEND') or len(body) != n or struct.unpack('>I', data[i+8+n:i+12+n])[0] != zlib.crc32(t+body): return False
                if t == b'IDAT': packed += body
                seen.append(t); i += 12+n
                if t == b'IEND': break
            w, h, depth, colour = struct.unpack('>IIBB', data[16:26]); z = zlib.decompressobj(); z.decompress(packed, 60_000_000)
            return i == len(data) and seen[-1] == b'IEND' and z.eof and not z.unused_data and not z.unconsumed_tail
        if data[:2] != b'\xff\xd8' or data[-2:] != b'\xff\xd9': return False
        i = 2
        while i < len(data)-2:
            if data[i] != 0xff: return False
            m = data[i+1]; n = struct.unpack('>H', data[i+2:i+4])[0]
            if m == 0xe0:
                if data[i+4:i+9] != b'JFIF\0' or n != 16: return False
            elif m not in (0xdb, 0xc0, 0xc1, 0xc2, 0xc4, 0xdd, 0xda): return False
            i += 2+n
            if m == 0xda:
                x = re.compile(rb'\xff(?![\x00\xd0-\xd7\xff])').search(data, i); i = x.start() if x else len(data)
        return i == len(data)-2
    except (struct.error, zlib.error, IndexError): return False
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
    pic = re.fullmatch(PICTURE, name) if name is not None else None
    if pic:
        if (hashlib.sha256(data).hexdigest(), pic[2]) not in listed(pic[1]): bad.append((where, 'picture not on the hand-written list', name))
        elif len(data) > 4_000_000: bad.append((where, 'picture larger than 4 MB', ''))
        elif not bare(data, pic[3]): bad.append((where, 'picture carries more than its picture', ''))
        if words:
            for m in words.finditer(where.lower()): bad.append((where, 'private word', m[0]))
        return
    if name is not None and name not in ALLOWED and not re.fullmatch(BEAST_TEXT, name): bad.append((where, 'not on the list', name))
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
