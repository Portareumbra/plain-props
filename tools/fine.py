"""fine.py - pieces made with full care: a high model of several million triangles, baked onto a game model.
python tools/fine.py bake <piece> <colour|roughness|normal|occlusion> --out DIR [--px 2048] [--step 0.001] : one map; each may run on its own machine
python tools/fine.py join <piece> --out DIR : game model, two far forms and the maps into <piece>.glb and <piece>_far.glb
python tools/fine.py high <piece> --out DIR [--step 0.001] : the high model with its materials as <piece>.blend
Wear has a cause: class Life below, one line for each sentence of the life sheet fine/<piece>.md.
The wood is scanned (fine/sources.json, all CC0). Each board gets its own place on the scan, its own real dents and cracks.
Metres. A part has its own axes: X along the grain, Z outwards."""
import sys, os, json, math, runpy, time
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(R, 'tools'))
import numpy as np, bpy
SCANS = os.environ.get('PROPS_SCANS') or os.path.join(R, 'scans')
BARK, BARKW, CLAY = 'bark_willow_02', 2.15, 'clay_floor_001'
STONE, STONEW = 'rock_boulder_dry', 1.8
STRIPS = {'wood_planks': (1.5, [.0007, .1362, .25, .3716, .4734, .5762, .6968, .7979, .8997, 1.0007]), 'weathered_brown_planks': (1.8, [.0391, .1162, .1919, .2698, .3469, .4231, .4998, .5769, .6543, .7305, .8071, .8853, .9641])}

# ---- noise and scans
def noise(p, f, seed):
    """smooth noise, -1 to 1, at points p (n, 3); f = waves per metre, one number or three"""
    q = (p*np.asarray(f, np.float32)+np.array([seed*3.17 % 91, seed*7.73 % 83, seed*1.91 % 97], np.float32)).astype(np.float32); i = np.floor(q).astype(np.int64); t = q-i; t = t*t*t*(t*(t*6-15)+10); r = np.zeros(len(p), np.float32)
    for c in range(8):
        o = np.array([c & 1, c >> 1 & 1, c >> 2 & 1]); j = i+o; h = (j[:, 0]*73856093 ^ j[:, 1]*19349663 ^ j[:, 2]*83492791 ^ (seed*2654435761 & 0xffffffff)) & 0xffffffff
        h = ((h ^ (h >> 15))*2246822519) & 0xffffffff; h = ((h ^ (h >> 13))*3266489917) & 0xffffffff; w = np.prod(np.where(o, t, 1-t), axis=1); r += w*((h >> 8).astype(np.float32)/8388607.5-1)
    return r
CACHE = {}
def scan(name, file):
    k = name+'/'+file
    if k not in CACHE:
        im = bpy.data.images.load(os.path.join(SCANS, name, file)); im.colorspace_settings.name = 'Non-Color'; w, h = im.size; a = np.empty(w*h*im.channels, np.float32); im.pixels.foreach_get(a); a = a.reshape(h, w, im.channels)[..., 0]
        # broad brightness out, only the relief of the grain stays
        n = 64; b = a[:h//n*n, :w//n*n].reshape(h//n, n, w//n, n).mean((1, 3)); a = a-np.kron(b, np.ones((n, n), np.float32))[:h, :w] if a.shape[0] % n == 0 else a-a.mean(); CACHE[k] = a/(a.std()+1e-9); bpy.data.images.remove(im)
    return CACHE[k]
def look(a, uv):
    h, w = a.shape; x = (uv[:, 0] % 1)*w-.5; y = (uv[:, 1] % 1)*h-.5; i = np.floor(x).astype(int); j = np.floor(y).astype(int); s = (x-i).astype(np.float32); t = (y-j).astype(np.float32); g = lambda j, i: a[j % h, i % w]
    return (g(j, i)*(1-s)+g(j, i+1)*s)*(1-t)+(g(j+1, i)*(1-s)+g(j+1, i+1)*s)*t

# ---- age: the same piece new, used or old. `<piece>_new` and `<piece>_old` as a name
AGES = {'new': dict(ch=(.45, .22, .10, .35, .35, .35, .30), deep=.35, tone=1.14, grey=-.10, dents=.4, rough=.6, seed=101, foot=.35), 'used': dict(ch=(1,)*7, deep=1.0, tone=1.0, grey=0.0, dents=1.0, rough=1.0, seed=0, foot=1.0), 'old': dict(ch=(.9, 1.5, 1.7, 1.0, 1.35, 1.4, 1.3), deep=1.45, tone=.90, grey=.20, dents=1.7, rough=1.35, seed=202, foot=1.3)}
AGE = dict(AGES['used'], name='used')
# looks: other proportions or the other plank scan, as `<piece>_<look>_<age>`
LOOKS = {'tall': (.93, .93, 1.22), 'wide': (1.24, 1.10, 1.0), 'low': (1.12, 1.12, .80), 'small': (.76, .76, .76), 'long': (1.35, 1.0, 1.0), 'dark': (1.0, 1.0, 1.0)}
def load(name):
    """the piece as a dictionary; its age is set for everything that is made afterwards"""
    base, *words = name.split('_'); age = next((w for w in words if w in AGES), 'used'); looks = [w for w in words if w not in AGES]; AGE.update(AGES[age], name=age, scale=np.ones(3), wood=None)
    for w in looks: AGE['scale'] = AGE['scale']*LOOKS[w]; AGE['seed'] += sum(map(ord, w))
    if 'dark' in looks: AGE.update(wood='weathered_brown_planks', tone=AGE['tone']*.82)
    p = runpy.run_path(os.path.join(R, 'fine', base+'.py')); p['FOOT'] *= AGE['foot']*AGE['scale'][2]; p['WOOD'] = AGE['wood'] if AGE['wood'] and p['WOOD'] == 'wood_planks' else p['WOOD']; AGE['paint'] = p.get('PAINT'); return p

# ---- life: what happened to the piece, in metres in the piece's own space, so that a mark runs on from board to board
POLISH, GRIME, BLEACH, RAW, DARK, WEAR = range(6)
def seg(q, a, b):
    """distance to the line a-b, place on it 0 to 1 (not clipped)"""
    d = b-a; t = ((q-a)@d)/max(d@d, 1e-12); return np.linalg.norm(q-a-np.clip(t, 0, 1)[:, None]*d, axis=1), t
class Life:
    """each word adds one event; apply() gives six channels and the depth that was lost"""
    def __init__(s, seed=1): s.E, s.R, s.seed, s.K = [], np.random.default_rng(seed+AGE['seed']), seed, []
    def add(s, ch, f, depth=0.0, rag=.35, always=False):
        """anything: f(points, normals) gives 0 to 1; rag = how torn its border is; always = made on purpose, the same at every age"""
        k = s.seed*17+len(s.E)
        def e(w, n, C, D):
            m = np.asarray(f(w, n), np.float32)
            if not m.any(): return
            m = np.clip(m*(1+rag*noise(w, 28, k)+rag*.8*noise(w, 95, k+1)), 0, 1); C[:, ch] = np.maximum(C[:, ch], m); D -= depth*m
        (s.K if always else s.E).append(e); return s
    def rub(s, line, r, amount=1.0, depth=0.0, face=None):
        """hands, rope or cloth along a line: darker, shining, a little lower"""
        L = np.asarray(line, float); fc = None if face is None else np.asarray(face, float)
        def f(w, n):
            d = np.min([seg(w, L[i], L[i+1])[0] for i in range(len(L)-1)], axis=0); m = amount*np.exp(-(d/r)**2); return m if fc is None else m*np.clip((n @ fc)*2, 0, 1)
        s.add(POLISH, f, depth, .25); return s
    def scratch(s, a, b, w=.0008, depth=.0003, face=None, bow=.0, ch=RAW, amount=.9):
        """one scratch from a to b, thin at its ends, skipping where the wood is low"""
        a, b = np.asarray(a, float), np.asarray(b, float); fc = None if face is None else np.asarray(face, float); L = np.linalg.norm(b-a); k = int(s.R.integers(1e6)); side = np.cross(b-a, fc if fc is not None else (0, 0, 1.)); side /= np.linalg.norm(side)+1e-12
        def e(W, n, C, D):
            c = (np.abs(W-(a+b)/2) < np.abs(b-a)/2+abs(bow)+.012).all(1) if fc is None else (np.abs((W-(a+b)/2)-((W-(a+b)/2)@fc)[:, None]*fc) < np.abs(b-a)/2+abs(bow)+.004).all(1) & (n@fc > .45)
            i = np.nonzero(c)[0]
            if not len(i): return
            q = W[i]; t = ((q-a)@(b-a))/L**2; q = q-(bow*(1-(2*t-1)**2))[:, None]*side
            if fc is not None: q = q-((q-a)@fc)[:, None]*fc
            d, t = seg(q, a, b); m = np.exp(-(d/w)**2)*np.clip(np.minimum(t, 1-t)*9, 0, 1)**.6*np.clip(.75+1.1*noise(q, 60, k), 0, 1)*amount; C[i, ch] = np.maximum(C[i, ch], m); D[i] -= depth*m
        s.E.append(e); return s
    def drag(s, c, along, across, face, n, length, w=(.0006, .0013), depth=(.0001, .0005), fan=.12, ch=RAW):
        """n scratches of one movement: middle c, all nearly parallel to `along`, spread over `across` (a vector, half width)"""
        along = np.asarray(along, float)/np.linalg.norm(along); across = np.asarray(across, float); u = across/np.linalg.norm(across)
        for _ in range(n):
            m = np.asarray(c, float)+across*s.R.uniform(-1, 1)+along*s.R.normal(0, .3)*length; d = along+u*s.R.normal(0, fan); d /= np.linalg.norm(d); h = d*length*float(s.R.uniform(.12, .55)); s.scratch(m-h, m+h, float(s.R.uniform(*w)), float(s.R.uniform(*depth)), face, float(s.R.normal(0, .035)*np.linalg.norm(h)), ch, float(s.R.uniform(.35, 1)))
        return s
    def split(s, a, b, w=.0016, depth=.006, face=None, mid=False):
        """the wood has opened: widest at a, closed at b, following the grain with a small wander; also over the edge. mid = it starts within the wood, closed at both ends"""
        a, b = np.asarray(a, float), np.asarray(b, float); k = int(s.R.integers(1e6)); fc = np.asarray(face if face is not None else (0, 0, 1.), float); d = (b-a)/np.linalg.norm(b-a); side = np.cross(d, fc); side /= np.linalg.norm(side); L = np.linalg.norm(b-a)
        def e(W, n, C, D):
            t = ((W-a)@d)/L; i = np.nonzero((t > -.2) & (t < 1) & (np.abs((W-a)@side) < .02) & (np.abs((W-a)@fc) < .06) & ((n@fc > .3) | (n@d < -.5)))[0]
            if not len(i): return
            t = np.clip(t[i], 0, 1); q = np.stack([t*L, t*0, t*0], 1); x = (W[i]-a)@side-.0035*(noise(q, 16, k)-noise(q[:1]*0, 16, k))-.0010*noise(q, 70, k+1); g = np.sqrt((1-t)*(np.clip(t*4, 0, 1) if mid else 1)); m = np.exp(-(x/(w*(.25+.75*g)))**2)*np.clip(g*2, 0, 1); C[i, 6] = np.maximum(C[i, 6], m); D[i] -= depth*m*g; lip = np.exp(-(x/(w*4))**2)*g; C[i, WEAR] = np.maximum(C[i, WEAR], .35*lip)
        s.E.append(e); return s
    def runs(s, z, length, amount=.8, per=70, ch=GRIME, where=None):
        """what the rain takes along: thin tongues downwards from the height z on upright faces"""
        k = int(s.R.integers(1e6))
        def f(w, n):
            q = w.copy(); q[:, 2] = w[:, 2]*.035; a = np.clip(noise(q, per, k)*1.5+.35, 0, 1); l = length*(.25+.9*np.clip(noise(q*[1, 1, 0], per*.4, k+1)+.5, 0, 1)); t = (z-w[:, 2])/l; m = amount*a*np.where(t > 0, np.exp(-t*1.6), 0)*(np.abs(n[:, 2]) < .6); return m if where is None else m*where(w, n)
        return s.add(ch, f, 0, .3)
    def ground(s, h, amount=.9):
        """mud and splashes from standing on the ground, thinning out up to the height h"""
        k = int(s.R.integers(1e6)); return s.add(GRIME, lambda w, n: amount*np.clip(1.25-w[:, 2]/(h*(1+.6*noise(w, 9, k)+.35*noise(w, 40, k+1))), 0, 1)**1.3, 0, .5)
    def sun(s, d, amount=.8, shade=None):
        """faces towards d have gone silver"""
        d = np.asarray(d, float)/np.linalg.norm(d); k = int(s.R.integers(1e6)); return s.add(BLEACH, lambda w, n: amount*np.clip(n@d*1.5-.25, 0, 1)*np.clip(.8+.7*noise(w, 5, k), 0, 1)*(1 if shade is None else shade(w, n)), 0, .3)
    def ring(s, c, r, face=(0, 0, 1.), amount=.7):
        """something wet stood here: a dark rim, fainter inside, one side missing"""
        c = np.asarray(c, float); fc = np.asarray(face, float); k = int(s.R.integers(1e6))
        def f(w, n): q = w-c; h = q@fc; d = np.linalg.norm(q-h[:, None]*fc, axis=1)+.0025*noise(w, 30, k); return amount*np.maximum(np.exp(-((d-r)/.0030)**2)*np.clip(.6+1.5*noise(w, 11, k+1), 0, 1), .22*(d < r))*(n@fc > .5)*(np.abs(h) < .03)
        return s.add(DARK, f, 0, .3)
    def spill(s, line, r, amount=.8):
        """oil or wine that ran along a line and soaked in"""
        L = np.asarray(line, float); k = int(s.R.integers(1e6)); return s.add(DARK, lambda w, n: amount*np.clip((r-np.min([seg(w, L[i], L[i+1])[0] for i in range(len(L)-1)], axis=0)-.45*r*noise(w, 35, k))/(r*.35), 0, 1), 0, .2)
    def knock(s, c, r, depth):
        """a blow: a bruise with crushed, paler wood"""
        c = np.asarray(c, float); s.add(WEAR, lambda w, n: np.exp(-(np.linalg.norm(w-c, axis=1)/r)**2), depth, .5); return s
    def apply(s, w, n):
        C = np.zeros((len(w), 7), np.float32); D = np.zeros(len(w), np.float32)
        for e in s.E: e(w, n, C, D)
        C = np.clip(C*np.array(AGE['ch'], np.float32), 0, 1); D *= AGE['deep']
        for e in s.K: e(w, n, C, D)
        return C, D

# ---- parts
class Part:
    def __init__(s, kind, size, warp, seed, wood='wood_planks', strip=None, mat='side', cap='end', shape=None, edge=.003, tone=(1, 0), nails=(), cracks=2, dents=6, segs=5, around=16, rough=1.0, cross=1, rings=1, wander=.0018, form=None, tool=None, tight=False, splits=(), life=None, weather=1.0, back=1.0, fine=1.0, bark=None):
        if AGE['name'] == 'new': splits, cracks = (), 0
        if AGE['name'] == 'old': cracks = cracks+1 if cracks else 0; splits = [(x0, y0, x1+(x1-x0)*.25, w*1.3, d*1.3) for x0, y0, x1, w, d in splits]
        tone = (tone[0]*AGE['tone'], float(np.clip(tone[1]+AGE['grey'], 0, .8))); dents = int(round(dents*AGE['dents'])); rough = rough*AGE['rough']
        s.__dict__.update(locals()); s.R = np.random.default_rng(seed*7919+13+AGE['seed']); s.extra = []; s.over = None
        if AGE.get('wood') and wood == 'wood_planks': s.wood = AGE['wood']
        w, L = STRIPS[wood]; k = strip if strip is not None else int(s.R.integers(len(L)-1)); s.vc = 1-(L[k]+L[k+1])/2; s.vw = (L[k+1]-L[k])*w-.014; s.scanw = w; ln = size[0] if kind == 'box' else size[1] if mat == 'side' else size[0]; s.u0 = float(s.R.uniform(.03, max(.031, .97-size[0]/w))); s.fl = (1, -1)[int(s.R.integers(2))]; s.eo = s.R.uniform(-.09, .09, 2)
        W = size[1] if kind == 'box' else .1
        s.crk = [(int(s.R.integers(2))*2-1, float(s.R.uniform(-.38, .38))*W, float(s.R.uniform(.12, .45))*size[0], float(s.R.uniform(.0005, .0011)), float(s.R.uniform(.0015, .004)), int(s.R.integers(2))*2-1) for _ in range(cracks)]
    def grids(s, step, high):
        """[(section, base points (a, b, 3), direction outwards, uv in metres for the game model)]"""
        out = []
        if s.kind != 'cyl':
            h = np.array(s.size)/2; r = min(s.edge, h.min()*.6)
            def ax(i):
                if high: e = np.linspace(0, r*1.6, max(3, int(r*1.6/step*1.6))); n = max(2, int((2*h[i]-3.2*r)/step)); return np.concatenate([-h[i]+e, np.linspace(-h[i]+1.6*r, h[i]-1.6*r, n+1)[1:-1], (h[i]-e)[::-1]])
                n = max(2, int(2*h[i]/s.grid)) if s.kind == 'rock' else s.segs if i == 0 else s.cross if i == 1 else 1; return np.r_[-h[i], np.linspace(-h[i]+r, h[i]-r, n+1), h[i]]
            A = [np.union1d(ax(i), getattr(s, 'lines', {}).get(i, [])) for i in range(3)]; L, W, T = s.size
            for a in range(3):
                b, c = (a+1) % 3, (a+2) % 3; B, C = np.meshgrid(A[b], A[c], indexing='ij')
                for g in (1, -1):
                    p = np.zeros(B.shape+(3,), np.float32); p[..., b] = B; p[..., c] = C; p[..., a] = g*h[a]; x, y, z = p[..., 0], p[..., 1], p[..., 2]
                    uv = np.stack([x+L/2, y+W/2 if (a, g) == (2, 1) else W+T/2-z if (a, g) == (1, 1) else W+T+W/2-y if a == 2 else 2*W+T+z+T/2] if a else [g*y+W/2, z+T/2], -1); out.append(('side' if a else 'cap%d' % g, p, uv, (L, 2*W+2*T) if a else (W, T)))
        else:
            L, r0 = s.size[0], s.size[1]; r = min(s.edge, r0*.4, L*.4); nt = int(2*math.pi*r0/step) if high else s.around; th = np.linspace(0, 2*math.pi, nt+1)
            na = max(4, int(r*1.6/step*1.6)) if high else 2; arc = np.linspace(0, math.pi/2, na+1); nc = max(4, int((r0-r)/step)) if high else s.rings; nl = max(2, int((L-2*r)/step)) if high else s.segs
            m = na//2; sec = [('cap-1', [(q, -L/2) for q in np.linspace(0, r0-r, nc+1)[:-1]]+[(r0-r+r*math.sin(a), -L/2+r-r*math.cos(a)) for a in arc[:m+1]]), ('side', [(r0-r+r*math.sin(a), -L/2+r-r*math.cos(a)) for a in arc[m:-1]]+[(r0, z) for z in np.linspace(-L/2+r, L/2-r, nl+1)]+[(r0-r+r*math.cos(a), L/2-r+r*math.sin(a)) for a in arc[1:na-m+1]]), ('cap1', [(r0-r+r*math.cos(a), L/2-r+r*math.sin(a)) for a in arc[na-m:]]+[(q, L/2) for q in np.linspace(r0-r, 0, nc+1)[1:]])]
            for n, l in sec:
                l = np.array(l, np.float32); rho, x = l[:, 0][:, None], l[:, 1][:, None]; p = np.stack([np.broadcast_to(x, (len(l), nt+1)), rho*np.cos(th), rho*np.sin(th)], -1).astype(np.float32); p[:, -1] = p[:, 0]
                if n == 'side': uv = np.stack([p[..., 0]+L/2, np.broadcast_to(2*math.pi*r0-th*r0, p.shape[:2])], -1); sz = (L, 2*math.pi*r0)
                else: g = 1 if n == 'cap1' else -1; uv = np.stack([g*p[..., 1]+r0, p[..., 2]+r0], -1); sz = (2*r0, 2*r0)
                out.append((n, p, uv, sz))
        return out
    def surf(s, sec, p, high):
        """from the base point to the finished one: worn edge, grain, dents, cracks. returns points and what the material wants to know"""
        n = len(p); r = np.full(n, min(s.edge, min(s.size)*.3), np.float32); sd = s.seed*31
        if s.mat == 'stone':
            h = (np.array(s.size)/2).astype(np.float32); r = np.clip(min(s.edge, h.min()*.6)*(1+.8*noise(p, 11, sd)), .002, h.min()*.85)[:, None]; q = np.clip(p, -(h-r), h-r); d = p-q; N = d/np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9); o = q+N*r; edge = np.clip((1-np.abs(N).max(1))/.29, 0, 1)
        elif s.kind == 'box':
            h = (np.array(s.size)/2).astype(np.float32)
            if high or s.mat != 'iron': r = r*(1+.7*noise(p, 16, sd)+.35*noise(p, 60, sd+1))+np.clip(noise(p, (18, 45, 45), sd+2)-.42, 0, 1)*.022*s.rough+np.clip(noise(p, 7, sd+3)-.45, 0, 1)*.012*s.rough
            r = np.clip(r, .0004, h.min()*.85)[:, None]; q = np.clip(p, -(h-r), h-r); d = p-q; l = np.linalg.norm(d, axis=1, keepdims=True); N = d/np.maximum(l, 1e-9); o = q+N*r; g1 = p*np.array([1, 0, 0]); o[:, 1] += s.wander*noise(g1+np.sign(p[:, 1:2])*np.array([0, 1, 0]), (5, 1, 1), sd+20)*np.clip(np.abs(p[:, 1])/h[1]*1.5-.5, 0, 1); edge = np.clip((1-np.abs(N).max(1))/.29, 0, 1)
        else:
            L, r0 = s.size[0], s.size[1]; rho = np.linalg.norm(p[:, 1:], axis=1); q = p.copy(); rr = min(s.edge, r0*.4, L*.4); k = np.minimum(1, (r0-rr)/np.maximum(rho, 1e-9)); q[:, 1:] *= k[:, None]; q[:, 0] = np.clip(p[:, 0], -(L/2-rr), L/2-rr); N = p-q; l = np.linalg.norm(N, axis=1, keepdims=True); N = np.where(l > 1e-7, N/np.maximum(l, 1e-9), 0); N[l[:, 0] <= 1e-7] = (0, 0, 0); edge = np.clip(np.abs(N[:, 0])*np.linalg.norm(N[:, 1:], axis=1)*2, 0, 1); o = p.copy()
            if s.shape is not None: m = s.shape(np.arctan2(p[:, 2], p[:, 1]), p[:, 0]/L+.5); o[:, 1:] *= m[:, None]
            if s.mat != 'iron': c = (np.clip(noise(p, 55, sd+2)-.35, 0, 1)*.02+np.clip(noise(p, 14, sd+3)-.3, 0, 1)*.008)*s.rough*edge; o -= N*c[:, None]
        g = s.fl
        if sec == 'side' and s.mat in ('side', 'plank'):
            if s.kind == 'box': yb = np.abs(N[:, 1]) > np.abs(N[:, 2]); f = min(1, s.vw/s.size[1]); v = np.where(yb, p[:, 2]+np.sign(p[:, 1])*s.vw*.28, p[:, 1]*f*np.where(p[:, 2] > 0, 1, -1)); u = np.where(yb, p[:, 0]+.013, p[:, 0])+np.where((p[:, 2] < 0) & ~yb, .21, 0)
            else: v = np.arctan2(p[:, 2], p[:, 1])*min(s.size[1], s.vw/2/math.pi*.98); u = p[:, 0]
            span = (s.size[0]+.23)/s.scanw; k = min(1, .91/span)   # a board starts where it fits the scan whole (squeezed a little if need be): nothing is folded back
            u0 = .03+(s.u0-.03) % max(.91-span*k, 1e-6)
            suv = np.stack([u0+(u+s.size[0]/2)/s.scanw*k, s.vc+g*v/s.scanw], 1)
        elif s.mat == 'plank': suv = np.stack([s.u0+(p[:, 1]+s.size[1])/s.scanw, s.vc+(p[:, 2]+s.vw*.5)/s.scanw], 1)
        else:        # the photographed end is a disc in a black square: a wide log is scaled down and kept off the edge
            big = s.size[1]*1.15 if s.kind == 'cyl' else .0; D0 = max(.45, big/.37); lim = max(.0, .40-big/D0) if big > .11 else .09; e = np.clip(s.eo, -lim, lim); suv = np.stack([.5+e[0]+p[:, 1]/D0, .5+e[1]+p[:, 2]/D0], 1)
        if s.mat != 'side' or sec == 'side': t = (suv[:, 0]-.03) % 1.88; suv[:, 0] = .03+np.where(t > .94, 1.88-t, t)      # never over the ends of the scanned boards
        if s.mat == 'stone': suv = p[:, :2]/STONEW
        suv = suv.astype(np.float32); cav = np.zeros(n, np.float32); stain = np.zeros(n, np.float32); bk = np.zeros((n, 3), np.float32)
        if high and s.bark is not None and sec == 'side':        # one joint at the back, no mirror; it has come off in places
            th = np.arctan2(p[:, 2], p[:, 1]); bk[:, 0] = .11+th*s.size[1]/BARKW+s.seed*.137 % .5; bk[:, 1] = p[:, 0]/BARKW+s.seed*.291 % 1; bk[:, 2] = s.bark(th, p[:, 0]/s.size[0]+.5)*np.clip((noise(p, (4, 13, 13), sd+50)+.35*noise(p, (18, 40, 40), sd+51)+.34)*14, 0, 1)
        if high and s.mat in ('side', 'plank'):
            flat = np.clip(1-edge*1.6, 0, 1); wood = sec == 'side' or s.mat == 'plank'; D = .0009*s.rough*noise(p, (3, 11, 11), sd+5)+.00035*noise(p, (9, 40, 40), sd+6)
            D += flat*(np.clip(look(scan(s.wood, 'disp.png'), suv), -4, 2.5)*.00022 if wood else np.clip(look(scan('TreeEnd004', 'TreeEnd004_2K-JPG_Displacement.jpg'), suv), -3, 3)*.00025)
            if bk[:, 2].any(): D += bk[:, 2]*min(1, s.size[1]/.09)*(.0045+.0020*np.clip(look(scan(BARK, 'disp.png'), bk[:, :2]), -2.2, 2.2))
            S = s.size
            for i in range(s.dents):
                c = p[int(s.R.integers(n))] if n else 0; a, b = float(s.R.uniform(.003, .010)), float(s.R.uniform(.0004, .0016)); d2 = (((p-c)/np.array([2.6, 1, 1]))**2).sum(1)/a**2; D -= b*np.exp(-d2)*s.rough
            if s.kind == 'box' and sec == 'side':
                for e, y0, l, w, dep, side in s.crk:
                    t = np.clip(1-(e*-p[:, 0]+S[0]/2)/l, 0, 1); t = np.clip(1-(S[0]/2-e*p[:, 0])/l, 0, 1); line = y0+.0035*noise(np.stack([p[:, 0], p[:, 0]*0, p[:, 0]*0], 1), 14, sd+9); wd = w*(.35+1.1*t); k = np.exp(-((p[:, 1]-line)/wd)**2)*np.sqrt(t)*(np.abs(N[:, 2]) > .8)*(p[:, 2]*side > 0); D -= dep*k; cav = np.maximum(cav, k)
            if s.kind == 'box' and sec.startswith('cap'): D += -.0012*np.clip(noise(p, (1, 120, 30), sd+11)-.1, 0, 1)*flat
            if s.kind == 'cyl' and s.mat == 'plank' and sec != 'side':
                for e, y0, l, w, dep, side in s.crk:
                    r0 = s.size[1]; l = l/s.size[0]*r0*2.2; t = np.clip(1-(r0-e*p[:, 1])/l, 0, 1); line = y0*14*r0+.004*noise(np.stack([p[:, 1], p[:, 1]*0, p[:, 1]*0], 1), 12, sd+9); k = np.exp(-((p[:, 2]-line)/(w*1.5*(.35+1.1*t)))**2)*np.sqrt(t); D -= dep*1.3*k; cav = np.maximum(cav, k)
            for x, y, z in s.nails:
                d = np.hypot(p[:, 0]-x, p[:, 1]-y); on = p[:, 2]*z > 0; D -= .0011*np.exp(-(d/.0075)**2)*on; dn = np.array(s.down); al = (p[:, 0]-x)*dn[0]+(p[:, 1]-y)*dn[1]; ac = (p[:, 0]-x)*-dn[1]+(p[:, 1]-y)*dn[0]; stain = np.maximum(stain, on*np.maximum(np.exp(-(d/.010)**2), .75*np.exp(-(ac/.0045)**2)*np.exp(-np.maximum(al, 0)/.030)*(al > 0)))
            if s.tool == 'adze' and s.kind == 'box':      # shallow scoops, one beside the other, each stroke a little off
                row = np.floor(p[:, 1]/.034+.5+.25*noise(p, (4, 0, 0), sd+30)); x = p[:, 0]/.046+.37*row+.35*noise(p, (9, 0, 0), sd+31); D -= .0011*s.weather*(1-(2*(x-np.floor(x))-1)**2)*(1-np.clip(2*np.abs(p[:, 1]/.034-row), 0, 1)**2*.6)*flat*(np.abs(N[:, 2]) > .7)*np.clip(.6+noise(p, 11, sd+32), 0, 1)
            if s.tool == 'knife' and s.kind == 'cyl':     # long flats of the drawknife, each stroke ends in a small step
                th = np.arctan2(p[:, 2], p[:, 1]); a = th/2/math.pi*9; ed = np.clip((.5-np.abs(a-np.floor(a)-.5))*7, 0, 1); a = np.floor(a); x = p[:, 0]/.11+a*.41+.3*noise(np.stack([p[:, 0], a*.31, a*0], 1), (7, 1, 1), sd+31); fr = x-np.floor(x); D -= .0010*fr*np.clip((1-fr)/.22, 0, 1)**.7*ed*(sec == 'side')
            for x0, y0, x1, w, dep in s.splits:           # from an end or a nail along the grain, right through the board
                t = np.clip((p[:, 0]-x0)/(x1-x0), 0, 1); on = (p[:, 0]-x0)*np.sign(x1-x0) > -.02; q = np.stack([p[:, 0], p[:, 0]*0, p[:, 0]*0], 1); line = y0+.0028*noise(q, 17, sd+40)+.0009*noise(q, 80, sd+41); k = np.exp(-((p[:, 1]-line)/(w*(.3+.8*np.sqrt(1-t))))**2)*np.clip(3*(1-t), 0, 1)*on*(np.abs(N[:, 1]) < .7); D -= dep*k*np.sqrt(1-t); cav = np.maximum(cav, k)
            if s.tight: D *= np.clip(np.abs(N[:, 2])*2-.6, 0, 1)
            o = o+N*D[:, None]
        if high and s.mat == 'stone':          # pits, pecked tooth marks, small breaks along the edges; the big shape is in form
            D = .0022*noise(o, 22, sd)+.0011*noise(o, 70, sd+1)+.0005*noise(o, 210, sd+2)-.010*np.clip(noise(o, 38, sd+3)-.42, 0, 1)*edge-.006*np.clip(noise(o, 55, sd+4)-.55, 0, 1)
            if s.tool == 'peck': D = .45*D-.0016*np.clip(noise(o, 130, sd+5)-.1, 0, 1)
            o = o+N*D[:, None]*s.rough; cav = np.clip(-D/.005, 0, 1)*.5
        if high and s.mat == 'clay': o = o+N*(.0008*noise(p, 38, sd)+.00025*noise(p, 160, sd+1))[:, None]
        if high and s.mat == 'iron': o = o+N*(.0005*noise(p, 70, sd)+.00025*noise(p, 240, sd+1)+.0006*noise(p, 25, sd+2))[:, None]
        raw = np.zeros(n, np.float32)
        if s.form is not None:
            f = s.form(o.astype(np.float64))
            if isinstance(f, tuple): f, e2 = f; edge = np.maximum(edge, e2)
            raw = np.zeros(n) if s.mat == 'stone' else np.clip(np.linalg.norm(f-o, axis=1)/.006-.5, 0, 1); o = f
        C = np.zeros((n, 7), np.float32)
        if high and s.life is not None:
            w0 = s.warp(o.astype(np.float64)); wn = s.warp((o+N*1e-3).astype(np.float64))-w0; wn /= np.maximum(np.linalg.norm(wn, axis=1, keepdims=True), 1e-9); C, D = s.life.apply(w0, wn)
            if s.tight: D *= np.clip(np.abs(N[:, 2])*2-.6, 0, 1)
            o = o+N*D[:, None]; cav = np.maximum(cav, C[:, 6])
        C[:, WEAR] = np.maximum(C[:, WEAR], .7*raw); loc = (s.warp(o.astype(np.float64)) if s.mat == 'stone' else p[:, [1, 2, 0]] if s.mat == 'plank' else p)+np.array([s.seed*.731 % 7, s.seed*.377 % 5, s.seed*.173 % 3]); return o, suv, np.concatenate([np.stack([edge, cav, stain], 1), C[:, :6], loc, bk], 1).astype(np.float32)
    down = (0, -1)
    def mesh(s, step, high, name):
        V, F, U, X, S, M, K, isl = [], [], [], [], [], [], [], []; n = 0
        for sec, p, uv, sz, tag in cut(s.grids(step, high), high, s.back if s.kind == 'box' else 1):
            a, b = p.shape[:2]; b0 = p.reshape(-1, 3); o, suv, at = s.surf(sec, b0, high); w = s.warp(o.astype(np.float64)); i = np.arange(a*b).reshape(a, b); f = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
            g = b0.astype(np.float64); fn = np.cross(g[f[:, 2]]-g[f[:, 0]], g[f[:, 3]]-g[f[:, 1]]); m = g[f].mean(1); out = m-s.core(m); z = s.warp(np.vstack([[0, 0, 0], np.eye(3)*1e-5]).astype(np.float64)); hand = np.linalg.det(z[1:]-z[0])
            if (fn*out).sum()*hand < 0: f = f[:, ::-1]          # judged before the part is bent; a steep form fooled it
            V.append(w); F.append(f+n); U.append(uv.reshape(-1, 2)); X.append(suv); S.append(at); K.append(np.round(b0*2e5).astype(np.int64)); M.append(np.full(len(f), {'side': 0, 'plank': 0, 'iron': 2, 'straw': 4, 'clay': 5, 'stone': 6}[s.mat] if sec == 'side' or s.mat != 'side' else 1)); isl.append((sec+tag, n, n+a*b, sz)); n += a*b
        return make(name, *[np.concatenate(q) for q in (V, F, U, X, S, M, K)], s.tone), isl
    def core(s, p):
        q = p.copy()
        if s.kind != 'cyl': h = np.array(s.size)/2; m = h.min()*.7; return np.clip(q, -(h-m), h-m)
        q[:, 1:] *= .25; q[:, 0] = np.clip(q[:, 0], -s.size[0]*.3, s.size[0]*.3); return q

LONG = .42
ATTR = ('mark', 'life', 'life2', 'loc', 'bark')
def cut(G, high, back=1):
    """long faces of the game model in pieces, or they would dictate the scale of the whole map"""
    for sec, p, uv, sz in G:
        b = ''
        if back != 1 and not high and sec == 'side':        # the face nobody looks at gets its own, smaller place on the map
            W, T = sz[1]/2-abs(p[0, 0, 2]), abs(p[0, 0, 2])*2 if np.ptp(p[..., 2]) < 1e-9 else np.ptp(p[..., 2]); W = sz[1]/2-T; uv = uv.copy()
            if np.ptp(p[..., 2]) < 1e-9 and p[0, 0, 2] < 0: uv[..., 1] -= W+T; sz = (sz[0], W); b = 'b'
            else: uv[..., 1] -= W*(uv[..., 1].min() > W+T+1e-6); sz = (sz[0], W+2*T)
        m = 1 if high or sec != 'side' else math.ceil(max(sz)/LONG); w = int(sz[1] > sz[0]); ax = int(np.ptp(uv[0, :, w]) > np.ptp(uv[:, 0, w])); n = p.shape[ax]-1; m = min(m, n)
        if m == 1: yield sec, p, uv, sz, b; continue
        for i in range(m):
            sl = [slice(None)]*2; sl[ax] = slice(i*n//m, (i+1)*n//m+1); q = uv[tuple(sl)].copy(); lo = q[..., w].min(); q[..., w] -= lo; z = list(sz); z[w] = float(np.ptp(q[..., w])); yield sec, p[tuple(sl)], q, tuple(z), b+'_%d' % (round(float(lo)*1e3))
def make(name, V, F, U, X, S, M, K, tone):
    """mesh with soft normals over the borders of its sections"""
    V = V*AGE.get('scale', 1)
    P = V[F]; fn = np.cross(P[:, 2]-P[:, 0], P[:, 3]-P[:, 1]); _, k = np.unique(K, axis=0, return_inverse=True); k = k.ravel(); N = np.zeros((k.max()+1, 3))
    for c in range(4):
        for a in range(3): N[:, a] += np.bincount(k[F[:, c]], fn[:, a], len(N))
    N = N[k]; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    dead = np.array([(F[:, i] == F[:, (i+1) % 4]) | (np.abs(P[:, i]-P[:, (i+1) % 4]).max(1) < 1e-9) for i in range(4)]).T      # quads that close to a point
    keep = np.ones(F.shape, bool); keep[dead] = False; ok = keep.sum(1) >= 3; F, keep, M = F[ok], keep[ok], M[ok]; cnt = keep.sum(1); L = F[keep]
    me = bpy.data.meshes.new(name); me.vertices.add(len(V)); me.vertices.foreach_set('co', V.astype(np.float32).ravel()); me.loops.add(len(L)); me.loops.foreach_set('vertex_index', L.astype(np.int32)); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int32)); me.polygons.foreach_set('material_index', M.astype(np.int32)); me.update(calc_edges=True)
    uv = me.uv_layers.new(name='UVMap'); uv.data.foreach_set('uv', U[L].astype(np.float32).ravel()); a = me.attributes.new('suv', 'FLOAT_VECTOR', 'POINT'); a.data.foreach_set('vector', np.c_[X, np.zeros(len(X))].astype(np.float32).ravel()); [me.attributes.new(q, 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', S[:, i*3:i*3+3].astype(np.float32).ravel()) for i, q in enumerate(ATTR)]
    me.polygons.foreach_set('use_smooth', np.ones(len(F), bool)); me.normals_split_custom_set_from_vertices(N.astype(np.float32)); o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); o['tone'] = float(tone[0]); o['grey'] = float(tone[1]); return o

class Rope:
    """three laid strands along a line; the game model is one tube"""
    def __init__(s, line, r, seed, tone=1.0, pitch=None): s.line, s.r, s.seed, s.tone, s.pitch, s.extra, s.life, s.over = np.array(line, float), r, seed, (tone*AGE['tone'], 0), pitch or r*7.5, [], None, None
    def marks(s, w, high): C = s.life.apply(w, w*0)[0] if high and s.life is not None else np.zeros((len(w), 7)); return np.concatenate([np.zeros((len(w), 3)), C[:, :6], w, w*0], 1)
    def path(s, step):
        P = s.line; d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; n = max(4, int(d[-1]/step)); t = np.linspace(0, d[-1], n+1); Q = np.stack([np.interp(t, d, P[:, i]) for i in range(3)], 1)
        for _ in range(int(.004/step)*2 if step < .003 else 0): Q[1:-1] = (Q[:-2]+2*Q[1:-1]+Q[2:])/4
        T = np.gradient(Q, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); u = np.cross(T[0], (0, 0, 1.) if abs(T[0][2]) < .9 else (1., 0, 0)); u /= np.linalg.norm(u); B = []
        for k in T: u = u-k*u.dot(k); u = u/np.linalg.norm(u); B.append(u)
        B = np.array(B); return Q, B, np.cross(T, B), t, d[-1]
    def mesh(s, step, high, name):
        rs = s.r/2.1
        Q, B, C, t, L = s.path(step if high else getattr(s, 'gstep', .009)); V = []; F = []; U = []; X = []; S = []; K = []; n = 0; isl = []
        for j in range(3 if high else 1):
            if high:
                w = 2*math.pi*(t/s.pitch+j/3); c = Q+(B*np.cos(w)[:, None]+C*np.sin(w)[:, None])*rs*1.12; m = max(16, int(2*math.pi*rs/step*1.3)); a = np.linspace(0, 2*math.pi, m+1); f = 5*(a[None]+2*math.pi*t[:, None]/(s.pitch*.55)); rr = rs*(1+.10*np.abs(np.cos(f/2))-.05); pt = c[:, None]+rr[..., None]*(B[:, None]*np.cos(a)[None, :, None]+C[:, None]*np.sin(a)[None, :, None])
                q = pt.reshape(-1, 3); pt = (q+np.stack([noise(q, 260, s.seed+i+j*5) for i in range(3)], 1)*.00035).reshape(pt.shape); pt[:, -1] = pt[:, 0]
            else: m = 8; a = np.linspace(0, 2*math.pi, m+1); pt = Q[:, None]+s.r*.98*(B[:, None]*np.cos(a)[None, :, None]+C[:, None]*np.sin(a)[None, :, None])
            k = pt.shape[0]; i = np.arange(k*(m+1)).reshape(k, m+1); f = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4); uv = np.stack([np.broadcast_to(t[:, None], (k, m+1)), np.broadcast_to(a[None]*s.r, (k, m+1))], -1).reshape(-1, 2); W = pt.reshape(-1, 3)
            e = np.cross(W[f[:, 2]]-W[f[:, 0]], W[f[:, 3]]-W[f[:, 1]]); cc = np.repeat(pt[:-1, :-1].mean(1), m, axis=0)
            if (e*(W[f].mean(1)-cc)).sum() < 0: f = f[:, ::-1]
            key = np.stack([np.full((k, m+1), j), np.broadcast_to(np.arange(k)[:, None], (k, m+1)), np.broadcast_to((np.arange(m+1) % m)[None], (k, m+1))], -1).reshape(-1, 3); isl.append(('side', n, n+len(W), (L, 2*math.pi*s.r)))
            g = 1 if high else max(1, math.ceil(L/LONG)); isl.pop()
            for q in range(g):
                a0, a1 = q*(k-1)//g, (q+1)*(k-1)//g; v = slice(a0*(m+1), (a1+1)*(m+1)); W1 = W[v]; u1 = uv[v].copy(); u1[:, 0] -= t[a0]; isl.append(('side%d' % q, n, n+len(W1), (float(t[a1]-t[a0]), 2*math.pi*s.r)))
                V.append(W1); F.append(f[a0*m:a1*m]-a0*(m+1)+n); U.append(u1); X.append(u1); S.append(s.marks(W1, high)); K.append(key[v]); n += len(W1)
            i = i-i.min()
            for end, idx in ((0, None), (1, None)):              # closed ends
                g = pt[0 if end == 0 else -1]; mid = g[:-1].mean(0); W2 = np.vstack([g[:-1], mid]); ff = np.array([(q, (q+1) % m, m, m) for q in range(m)]); nn = np.cross(W2[ff[0, 1]]-W2[ff[0, 0]], mid-W2[ff[0, 0]]); dr = Q[0]-Q[1] if end == 0 else Q[-1]-Q[-2]
                if nn.dot(dr) < 0: ff = ff[:, [1, 0, 2, 3]]
                an = np.linspace(0, 2*math.pi, m, endpoint=False); uu = np.vstack([np.stack([s.r+s.r*np.cos(an), s.r+s.r*np.sin(an)], 1), [[s.r, s.r]]]); isl.append(('cap%d' % end, n, n+m+1, (2*s.r, 2*s.r))); V.append(W2); F.append(ff+n); U.append(uu); X.append(uu); S.append(s.marks(W2, high)); K.append(np.stack([np.full(m+1, 9+end+j*3), np.arange(m+1), np.zeros(m+1, int)], 1)); n += m+1
        F = np.concatenate(F); return make(name, np.concatenate(V), F, np.concatenate(U), np.concatenate(X), np.concatenate(S), np.full(len(F), 3), np.concatenate(K), s.tone), isl

# ---- helpers for the pieces
def at(x, y, z, o, bow=0.0, twist=0.0, L=1.0):
    """rigid place: where the three axes of the part point to and where its middle lies; bow and twist in metres and degrees over the length"""
    M = np.stack([np.asarray(q, float)/np.linalg.norm(q) for q in (x, y, z)], 1); o = np.asarray(o, float)
    def f(p):
        t = 2*p[:, 0]/L; a = math.radians(twist)*t; q = np.stack([p[:, 0], p[:, 1]*np.cos(a)-p[:, 2]*np.sin(a), p[:, 1]*np.sin(a)+p[:, 2]*np.cos(a)+bow*(t*t-.35)], 1); return q@M.T+o
    return f
def nail(board, x, y, z, seed, r=.0058):
    """a forged head, driven into the board; it goes along with the bend of the board"""
    T = board.size[2]/2; ang = seed*1.7; c, s = math.cos(ang), math.sin(ang)
    def w(p): return board.warp(np.stack([x+p[:, 1]*c-p[:, 2]*s, y+p[:, 1]*s+p[:, 2]*c, z*(T-.0006+p[:, 0])], 1))
    def sh(th, t): return (.93+.09*np.cos(4*th)+.05*np.cos(th*3+seed))*(1-.30*np.clip(t, 0, 1))
    board.extra.append(Part('cyl', (.0046, r), w, seed, mat='iron', shape=sh, edge=.0014, around=9, segs=1))

def cloven(r, c, cuts):
    """the section of a split log: a circle of radius r round c, cut by lines (direction, distance from the axis). gives shape and bark for a part of that radius"""
    def two(th):
        a, b = np.cos(th), np.sin(th); q = a*c[0]+b*c[1]; o = q+np.sqrt(np.maximum(q*q+r*r-c[0]**2-c[1]**2, 1e-9)); m = np.full(np.shape(th), 9.); 
        for w, d in cuts: k = a*math.cos(w)+b*math.sin(w); m = np.minimum(m, np.where(k > 1e-3, d/np.maximum(k, 1e-3), 9))
        return o, m
    return lambda th, t: np.minimum(*two(th))/r*(1+.02*np.sin(3*th+5*t)), lambda th, t: (two(th)[0] < two(th)[1]-.0005)*1.0
def stick(a, b, r0, r1, seed, bow=.01, knots=3, **k):
    """a grown pole from a to b: it bends, gets thinner, has knots where branches were. local Z looks up when it lies"""
    a, b = np.asarray(a, float), np.asarray(b, float); d = b-a; L = float(np.linalg.norm(d)); d /= L; x = np.cross((0, 0, 1.) if abs(d[2]) < .9 else (0, 1., 0), d); x /= np.linalg.norm(x); y = np.cross(d, x); R = np.random.default_rng(seed); c = R.normal(0, 1, (2, 3))*[1, .5, .3]*bow; f = at(d, x, y, (a+b)/2); rm = max(r0, r1); K = [(R.uniform(-3, 3), R.uniform(.06, .94), R.uniform(.06, .17)) for _ in range(knots)]; q = R.uniform(0, 6, 2)
    def warp(p): t = p[:, 0]/L+.5; w = [sum(c[i, j]*np.sin((j+1)*math.pi*t) for j in range(3)) for i in (0, 1)]; return f(p)+w[0][:, None]*x+w[1][:, None]*y
    def shape(th, t):
        m = (r0+(r1-r0)*t)/rm*(1+.030*np.cos(2*th+q[0])+.016*np.cos(3*th+q[1]+5*t))
        for h, z, s in K: m = m+s*np.exp(-(((th-h+math.pi) % (2*math.pi)-math.pi)/.55)**2-((t-z)*L/(rm*1.1))**2)
        return m
    return Part('cyl', (L, rm), warp, seed, shape=shape, **{'edge': .003, 'around': 12, 'segs': max(4, int(L/.075)), 'rough': .7, 'dents': 8, **k})
def settle(q, z=0.0):
    """lay a finished part down: its lowest point comes to the height z"""
    lo = min(float(q.warp(q.surf(g[0], g[1].reshape(-1, 3), False)[0].astype(np.float64))[:, 2].min()) for g in q.grids(1, False)); q.warp = lambda p, f=q.warp: f(p)+(0, 0, z-lo); return q
def turns(o, u, v, n, side=(0, 0, 0), sq=.6, m=22):
    """a cord n times round something: middle o, half axes u and v, `side` = the way to go in each turn"""
    o, u, v, side = [np.asarray(q, float) for q in (o, u, v, side)]; F = np.linspace(0, 2*math.pi*n, int(m*n)+1); g = lambda q: np.sign(q)*np.abs(q)**sq; return [o+u*g(math.cos(f))+v*g(math.sin(f))+side*(f/2/math.pi-n/2) for f in F]

# ---- materials
def nodes(name):
    m = bpy.data.materials.new(name); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); return m, t
class G:
    """a few words for shader nodes"""
    def __init__(s, t): s.t = t
    def n(s, k, **p):
        x = s.t.nodes.new(k)
        for a, b in p.items(): setattr(x, a, b)
        return x
    def l(s, a, b): s.t.links.new(a, b)
    def put(s, sock, v):
        if hasattr(v, 'is_output'): s.l(v, sock)
        else: sock.default_value = v if not isinstance(v, tuple) or len(v) != 3 or sock.type == 'VECTOR' else (*v, 1)
    def m(s, op, a, b=0.0, c=0.0, clamp=False): x = s.n('ShaderNodeMath', operation=op, use_clamp=clamp); s.put(x.inputs[0], a); s.put(x.inputs[1], b); s.put(x.inputs[2], c); return x.outputs[0]
    def mix(s, f, a, b, kind='MIX'): x = s.n('ShaderNodeMix', data_type='RGBA', blend_type=kind); s.put(x.inputs[0], f); s.put(x.inputs[6], a); s.put(x.inputs[7], b); return x.outputs[2]
    def vec(s, v, k): x = s.n('ShaderNodeVectorMath', operation='MULTIPLY'); s.l(v, x.inputs[0]); x.inputs[1].default_value = k; return x.outputs[0]
    def hsv(s, c, sat, val): x = s.n('ShaderNodeHueSaturation'); s.put(x.inputs['Color'], c); s.put(x.inputs['Saturation'], sat); s.put(x.inputs['Value'], val); return x.outputs[0]
    def ramp(s, v, a, b, c=0.0, d=1.0): x = s.n('ShaderNodeMapRange', interpolation_type='SMOOTHSTEP'); [s.put(x.inputs[i], q) for i, q in enumerate((v, a, b, c, d))]; return x.outputs[0]
    def noise(s, scale, detail=6, vec=None, rough=.6): x = s.n('ShaderNodeTexNoise'); x.inputs['Scale'].default_value = scale; x.inputs['Detail'].default_value = detail; x.inputs['Roughness'].default_value = rough; s.l(vec or s.pos, x.inputs['Vector']); return x.outputs[0]
    def img(s, d, f, vec, data=False): x = s.n('ShaderNodeTexImage'); x.image = bpy.data.images.load(os.path.join(SCANS, d, f), check_existing=True); x.interpolation = 'Cubic'; x.image.colorspace_settings.name = 'Non-Color' if data else 'sRGB'; s.l(vec, x.inputs[0]); return x.outputs[0]
def materials(wood, foot, samples, bark=False, clay=False, stone=False):
    out = []
    for kind in ('side', 'end', 'iron', 'rope', 'straw')+(('clay',) if clay or stone else ())+(('stone',) if stone else ()):
        m, t = nodes(kind); g = G(t); geo = g.n('ShaderNodeNewGeometry'); g.pos = geo.outputs['Position']; suv = g.n('ShaderNodeAttribute', attribute_name='suv').outputs['Vector']; mk = g.n('ShaderNodeSeparateXYZ'); g.l(g.n('ShaderNodeAttribute', attribute_name='mark').outputs['Vector'], mk.inputs[0]); edge, cav, stain = mk.outputs
        tone = g.n('ShaderNodeAttribute', attribute_type='OBJECT', attribute_name='tone').outputs['Fac']; life = g.n('ShaderNodeSeparateXYZ'); g.l(g.n('ShaderNodeAttribute', attribute_name='life').outputs['Vector'], life.inputs[0]); polish, grime, bleach = life.outputs; life = g.n('ShaderNodeSeparateXYZ'); g.l(g.n('ShaderNodeAttribute', attribute_name='life2').outputs['Vector'], life.inputs[0]); raw, dark, wear = life.outputs; loc = g.n('ShaderNodeAttribute', attribute_name='loc').outputs['Vector']; grey = g.n('ShaderNodeAttribute', attribute_type='OBJECT', attribute_name='grey').outputs['Fac']; z = g.n('ShaderNodeSeparateXYZ'); g.l(g.pos, z.inputs[0]); z = z.outputs[2]
        ao = g.n('ShaderNodeAmbientOcclusion', samples=16, only_local=False); ao.inputs['Distance'].default_value = .040; joint = g.ramp(ao.outputs['AO'], .85, .25); blot = g.noise(7, 5); fine = g.noise(90, 6); big = g.noise(2.6, 3)
        if kind in ('side', 'end'):
            if kind == 'side': c = g.img(wood, 'diff.jpg', suv); ro = g.img(wood, 'rough.jpg', suv, True); hi = g.img(wood, 'disp.png', suv, True)
            else: c = g.mix(1.0, g.img('TreeEnd004', 'TreeEnd004_2K-JPG_Color.jpg', suv), (.38, .29, .21), 'MULTIPLY'); ro = .85; hi = g.img('TreeEnd004', 'TreeEnd004_2K-JPG_Displacement.jpg', suv, True)
            ga = g.n('ShaderNodeGamma'); ga.inputs[1].default_value = 1.35; g.l(g.mix(1.0, c, (1.75, 1.75, 1.75), 'MULTIPLY'), ga.inputs[0]); c = g.hsv(ga.outputs[0], g.m('SUBTRACT', 1.05, grey), tone)
            # the scan is soft from near by: pores, year lines and slow changes of the wood itself, drawn along the grain
            if kind == 'side': pore = g.ramp(g.noise(1, 3, g.vec(loc, (22, 420, 420)), .7), .54, .68); year = g.noise(1, 4, g.vec(loc, (4, 95, 95))); slow = g.noise(1, 3, g.vec(loc, (2.3, 15, 15)))
            else: pore = g.ramp(g.noise(520, 2, loc), .56, .70); year = g.noise(60, 4, loc); slow = g.noise(14, 3, loc)
            c = g.mix(1.0, c, g.mix(g.ramp(year, .30, .70), (.70, .66, .62), (1.20, 1.19, 1.17)), 'MULTIPLY'); c = g.mix(1.0, c, g.mix(g.ramp(slow, .32, .68), (.74, .71, .72), (1.26, 1.16, 1.02)), 'MULTIPLY'); c = g.mix(g.m('MULTIPLY', pore, .62), c, g.mix(1.0, c, (.30, .25, .21), 'MULTIPLY'))
            r = g.m('ADD', g.m('ADD', g.m('MULTIPLY', ro, .40), .27), g.m('MULTIPLY', pore, .14)); K = lambda f, col, rr, k=1.0: (g.mix(g.m('MULTIPLY', f, k), c, col), g.m('ADD', g.m('MULTIPLY', r, g.m('SUBTRACT', 1, g.m('MULTIPLY', f, k))), g.m('MULTIPLY', g.m('MULTIPLY', f, k), rr)))
            if bark and kind == 'side': bv = g.n('ShaderNodeAttribute', attribute_name='bark').outputs['Vector']; bm = g.n('ShaderNodeSeparateXYZ'); g.l(bv, bm.inputs[0]); bm = bm.outputs[2]; c = g.mix(bm, c, g.hsv(g.img(BARK, 'diff.jpg', bv), g.m('SUBTRACT', 1.1, grey), .72)); bleach = g.m('MULTIPLY', bleach, g.m('SUBTRACT', 1, g.m('MULTIPLY', bm, .8))); r = g.m('ADD', g.m('MULTIPLY', r, g.m('SUBTRACT', 1, bm)), g.m('MULTIPLY', bm, .90))
            c, r = K(bleach, g.hsv(c, .42, 1.75), .80, .85)
            c, r = K(polish, g.mix(1.0, c, (.86, .73, .58), 'MULTIPLY'), .26, .92)
            worn = g.m('MAXIMUM', g.m('MULTIPLY', g.ramp(edge, .30, .90), g.ramp(fine, .34, .58, .25, 1)), wear); c, r = K(worn, g.mix(.35, g.mix(1.0, c, (2.1, 1.95, 1.75), 'MULTIPLY'), (.36, .235, .135)), .58, .62)
            c, r = K(raw, g.mix(.5, g.mix(1.0, c, (2.6, 2.3, 2.0), 'MULTIPLY'), (.44, .30, .175)), .82, .80)
            c, r = K(dark, g.mix(1.0, c, (.30, .25, .22), 'MULTIPLY'), .46, .9)
            band = g.m('MULTIPLY', g.ramp(ao.outputs['AO'], .97, .62), g.ramp(blot, .25, .62, .35, 1)); c, r = K(band, (.105, .078, .052), .92, .62)
            c, r = K(g.m('MULTIPLY', grime, g.ramp(fine, .25, .6, .7, 1)), g.mix(g.ramp(blot, .4, .6), (.045, .033, .023), (.115, .088, .060)), .94, .80)
            c, r = K(g.m('MULTIPLY', joint, g.ramp(blot, .25, .6, .6, .95)), (.018, .013, .009), .95); c, r = K(stain, (.035, .017, .010), .80, .75); c, r = K(cav, (.010, .007, .005), .95, .92)
            up = g.n('ShaderNodeSeparateXYZ'); g.l(geo.outputs['Normal'], up.inputs[0]); c, r = K(g.m('MULTIPLY', g.ramp(up.outputs[2], .6, .98), g.ramp(big, .40, .66, 0, 1)), (.30, .25, .19), .9, .12)
            if foot: wet = g.ramp(g.m('ADD', z, g.m('MULTIPLY', g.m('SUBTRACT', big, .5), foot*2.2)), foot*1.25, foot*.45); c, r = K(wet, g.mix(1.0, c, (.36, .33, .30), 'MULTIPLY'), .42, .85)
            d = .0009 if kind == 'side' else .0005; hi = g.m('SUBTRACT', g.m('MULTIPLY', hi, .8), g.m('MULTIPLY', pore, .45))
        elif kind == 'iron': f = g.m('MULTIPLY', g.ramp(g.noise(60, 8), .42, .66), g.m('SUBTRACT', 1, g.m('MULTIPLY', grey, g.ramp(g.noise(210, 6), .62, .40, .35, 1)))); c = g.mix(f, (.100, .092, .088), (.135, .052, .020)); c = g.mix(g.m('MULTIPLY', g.ramp(edge, .4, 1), .5), c, (.150, .140, .132)); c = g.mix(g.m('MULTIPLY', joint, .7), c, (.025, .013, .008)); r = g.ramp(f, 0, 1, .50, .90); rub = g.m('MAXIMUM', polish, g.m('MULTIPLY', raw, .8)); c = g.mix(g.m('MULTIPLY', rub, .75), c, (.200, .186, .172)); r = g.m('SUBTRACT', r, g.m('MULTIPLY', rub, .28)); c = g.mix(g.m('MULTIPLY', grime, .7), c, (.075, .050, .032)); r = g.m('MAXIMUM', r, g.m('MULTIPLY', grime, .92)); c = g.mix(g.m('MULTIPLY', wear, .6), c, (.27, .255, .24)); r = g.m('SUBTRACT', r, g.m('MULTIPLY', wear, .30)); r = g.ramp(r, .50, .90, .50, .70); hi = g.noise(420, 6); d = .0003
        elif kind == 'straw':          # loc = along the stalk, across it, a number of its own; grey 0 = straw, 1 = peeled willow
            k = g.noise(1, 2, g.vec(loc, (3, 2, 9))); f = g.noise(1, 5, g.vec(loc, (14, 900, 40)), .7); c = g.mix(grey, g.mix(g.ramp(k, .36, .64), (.33, .215, .085), (.60, .44, .21)), g.mix(g.ramp(k, .36, .64), (.125, .058, .028), (.37, .225, .115))); c = g.mix(1.0, c, g.mix(g.ramp(f, .3, .7), (.62, .58, .52), (1.15, 1.12, 1.08)), 'MULTIPLY'); c = g.mix(1.0, c, g.mix(g.ramp(blot, .3, .7), (.78, .75, .72), (1.1, 1.08, 1.05)), 'MULTIPLY'); c = g.hsv(c, 1.0, tone); r = .72
            K = lambda f, col, rr, k=1.0: (g.mix(g.m('MULTIPLY', f, k), c, col), g.m('ADD', g.m('MULTIPLY', r, g.m('SUBTRACT', 1, g.m('MULTIPLY', f, k))), g.m('MULTIPLY', g.m('MULTIPLY', f, k), rr)))
            c, r = K(bleach, g.hsv(c, .50, 1.45), .75, .8); c, r = K(polish, g.mix(1.0, c, (.72, .58, .42), 'MULTIPLY'), .34, .9); c, r = K(dark, g.mix(1.0, c, (.34, .28, .24), 'MULTIPLY'), .5, .9); c, r = K(raw, (.62, .47, .26), .7, .8); c, r = K(g.m('MULTIPLY', grime, g.ramp(fine, .25, .6, .6, 1)), (.090, .066, .044), .92, .85); c, r = K(g.ramp(ao.outputs['AO'], .75, .25, 0, .85), (.030, .019, .010), .95); c, r = K(cav, (.012, .008, .005), .95); hi = f; d = .0003
        elif kind == 'clay':           # grey 0 = red clay, 1 = pale clay; stain = a painted band
            def box(file, data): x = g.n('ShaderNodeTexImage', projection='BOX', projection_blend=.35); x.image = bpy.data.images.load(os.path.join(SCANS, CLAY, file), check_existing=True); x.image.colorspace_settings.name = 'Non-Color' if data else 'sRGB'; g.l(g.vec(loc, (1/1.1,)*3), x.inputs[0]); return x.outputs[0]
            s1 = g.hsv(box('diff.jpg', False), .55, 1.0); dv = g.mix(1.0, s1, (2.5, 2.9, 3.6), 'MULTIPLY'); c = g.mix(grey, (.40, .150, .068), (.50, .355, .215)); c = g.mix(.75, c, g.mix(1.0, c, dv, 'MULTIPLY')); c = g.mix(g.ramp(g.noise(5, 4), .40, .72), c, g.mix(1.0, c, (1.28, 1.20, 1.10), 'MULTIPLY')); c = g.mix(g.m('MULTIPLY', g.ramp(g.noise(3.1, 3, None, .5), .56, .74), .62), c, g.mix(1.0, c, (.42, .40, .42), 'MULTIPLY')); c = g.hsv(c, 1.0, tone)
            if AGE.get('paint'): from goods import paint; c = paint(g, c, tone, AGE['paint'])
            grit = g.noise(620, 2); c = g.mix(g.m('MULTIPLY', g.ramp(grit, .68, .72), .55), c, (.62, .52, .40)); c = g.mix(g.m('MULTIPLY', g.ramp(grit, .33, .29), .6), c, (.10, .055, .035)); c = g.mix(g.m('MULTIPLY', g.ramp(fine, .40, .65), .22), c, g.mix(1.0, c, (.70, .66, .62), 'MULTIPLY')); r = g.m('ADD', .74, g.m('MULTIPLY', fine, .16))
            if AGE.get('paint'): r = g.m('MULTIPLY', r, AGE['paint'][3])
            K = lambda f, col, rr, k=1.0: (g.mix(g.m('MULTIPLY', f, k), c, col), g.m('ADD', g.m('MULTIPLY', r, g.m('SUBTRACT', 1, g.m('MULTIPLY', f, k))), g.m('MULTIPLY', g.m('MULTIPLY', f, k), rr)))
            c, r = K(g.m('MULTIPLY', stain, g.ramp(g.noise(38, 6), .30, .50, .25, 1)), (.050, .030, .024), .58, .92); c, r = K(bleach, g.mix(g.ramp(fine, .3, .6), (.46, .40, .32), (.66, .61, .53)), .92, .75); c, r = K(polish, g.mix(1.0, c, (.80, .72, .64), 'MULTIPLY'), .42, .9); c, r = K(dark, g.mix(1.0, c, (.42, .36, .33), 'MULTIPLY'), .50, .9); c, r = K(raw, g.mix(.5, g.mix(grey, (.52, .21, .095), (.60, .45, .29)), dv, 'MULTIPLY'), .92); c, r = K(wear, g.mix(1.0, c, (1.35, 1.32, 1.28), 'MULTIPLY'), .85, .8)
            c, r = K(g.m('MULTIPLY', grime, g.ramp(fine, .25, .6, .6, 1)), g.mix(g.ramp(blot, .4, .6), (.060, .044, .030), (.135, .102, .068)), .94, .85); c, r = K(g.m('MULTIPLY', joint, .7), (.040, .028, .019), .95); c, r = K(cav, (.030, .016, .010), .95)
            if foot: wet = g.ramp(g.m('ADD', z, g.m('MULTIPLY', g.m('SUBTRACT', big, .5), foot*2.2)), foot*1.25, foot*.45); c, r = K(wet, g.mix(1.0, c, (.52, .48, .45), 'MULTIPLY'), .62, .8)
            hi = g.m('ADD', g.m('MULTIPLY', box('disp.png', True), .7), g.m('MULTIPLY', fine, .3)); d = .0008
        elif kind == 'stone': c, r, hi, d = __import__('stone').shade(locals())
        else: f = g.noise(700, 4); c = g.mix(g.ramp(f, .3, .7), (.20, .135, .070), (.44, .33, .19)); c = g.mix(1.0, c, g.mix(g.ramp(blot, .35, .65), (.68, .64, .58), (1.05, 1.03, 1.0)), 'MULTIPLY'); c = g.mix(g.ramp(ao.outputs['AO'], .8, .3, 0, .8), c, (.035, .022, .012)); c = g.mix(g.m('MULTIPLY', polish, .8), c, g.mix(1.0, c, (.42, .34, .27), 'MULTIPLY')); c = g.mix(g.m('MULTIPLY', grime, .75), c, (.060, .045, .031)); c = g.mix(g.m('MULTIPLY', bleach, .6), c, (.42, .37, .29)); r = g.m('SUBTRACT', .93, g.m('MULTIPLY', polish, .38)); hi = f; d = .0005
        bu = g.n('ShaderNodeBump'); bu.inputs['Distance'].default_value = d; bu.inputs['Strength'].default_value = .8; g.l(hi, bu.inputs['Height']); pb = g.n('ShaderNodeBsdfPrincipled'); g.put(pb.inputs['Base Color'], c); g.put(pb.inputs['Roughness'], r); g.l(bu.outputs[0], pb.inputs['Normal']); em = g.n('ShaderNodeEmission'); o = g.n('ShaderNodeOutputMaterial'); m['x'] = 1
        orm = g.n('ShaderNodeCombineColor'); orm.name = 'orm'; g.put(orm.inputs[0], r); orm.inputs[1].default_value = pb.inputs['Metallic'].default_value = float(kind == 'iron')
        out.append((m, g, dict(colour=c, roughness=orm.outputs[0]), pb, em, o))
    return out

# ---- game model
def pack(isl, px, gap=9):
    """rectangles into one square by shelves; the greatest scale that fits. isl = [(w, h)] in metres -> places and pixels per metre"""
    def tryit(k, order):
        P = [None]*len(isl); shelves = []; top = gap
        for i in sorted(range(len(isl)), key=order):
            w, h = isl[i]; tu = h > w; w, h = (h*k, w*k) if tu else (w*k, h*k); fit = next((s for s in shelves if s[0]+w+gap <= px and h <= s[2]), None)
            if fit is None:
                if top+h+gap > px or 2*gap+w > px: return None
                fit = [gap, top, h]; shelves.append(fit); top += h+gap
            P[i] = (fit[0], fit[1], tu); fit[0] += w+gap
        return P
    a, b = 1.0, px*4.0; O = [lambda i: -min(isl[i]), lambda i: -max(isl[i]), lambda i: -isl[i][0]*isl[i][1]]
    for _ in range(40):
        c = (a+b)/2; a, b = (c, b) if any(tryit(c, o) for o in O) else (a, c)
    return next(q for q in (tryit(a, o) for o in O) if q), a
def low(parts, px):
    O, I, W = [], [], {}
    for i, q in enumerate(parts):
        o, isl = q.mesh(1, False, f'game_{i:02d}'); O.append(o); g = {}
        for sec, a, b, sz in isl: g.setdefault((sec, sz), []).append((a, b))
        for k, v in g.items(): m = getattr(q, 'fine', 1)*(q.back if k[0].startswith('sideb') else 1); W[len(I)] = m; I.append((o, tuple(x*m for x in k[1]), v))
    N = [x.mesh(1, False, f'nail_{i:02d}_{j}') for i, q in enumerate(parts) for j, x in enumerate(q.extra)]; first = len(I)
    for o, isl in N[:1]: I += [(o, (s[0]*1.6, s[1]*1.6), [(a, b)]) for sec, a, b, s in isl]
    P, k = pack([s for _, s, _ in I], px)
    for o, isl in N[1:]: I += [(o, (s[0]*1.6, s[1]*1.6), [(a, b)]) for sec, a, b, s in isl]; P += P[first:first+len(isl)]
    for j, ((o, s, R_), (x, y, tu)) in enumerate(zip(I, P)):
        me = o.data; n = len(me.loops); uv = np.empty(n*2, np.float32); me.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2); vi = np.empty(n, np.int32); me.loops.foreach_get('vertex_index', vi)
        for a, b in R_: w = (vi >= a) & (vi < b); q = uv[w]*W.get(j, 1.6); q = np.stack([s[1]-q[:, 1], q[:, 0]], 1) if tu else q; uv[w] = (q*k+(x, y))/px+10
        me.uv_layers[0].data.foreach_set('uv', uv.ravel())
    O += [o for o, _ in N]
    for o in O: me = o.data; uv = np.empty(len(me.loops)*2, np.float32); me.uv_layers[0].data.foreach_get('uv', uv); me.uv_layers[0].data.foreach_set('uv', uv-10); me.update()
    return O, k

if __name__ == '__main__':
    a = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else sys.argv[1:]; opt = lambda n, d: a[a.index(n)+1] if n in a else d
    do, name = a[0], a[1]; OUT = os.path.abspath(opt('--out', 'results')); px = int(opt('--px', 2048)); step = float(opt('--step', .001)); os.makedirs(OUT, exist_ok=True); t0 = time.time()
    sys.modules['fine'] = sys.modules['__main__']; bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; piece = load(name); px = piece.get('PX', px); parts = piece['parts'](); L, k = low(parts, px); g = k*2048/px; step = max(step, (.9 if g > 700 else 1.4)/g) if do == 'bake' else step          # finer than a pixel only costs memory: stall and cart burst
    if do in ('bake', 'high'):
        what = a[2] if do == 'bake' else 'look'; mats = materials(piece['WOOD'], piece['FOOT'], 1, piece.get('BARK', False), piece.get('CLAY', False), piece.get('STONE', False)); H = []; tri = 0
        for i, q in enumerate(parts):
            H.append([x.mesh(step, True, f'high_{i:02d}_o{n}')[0] for n, x in enumerate(q.over or [q])][::1]+[x.mesh(.0004, True, f'high_{i:02d}_{n+1}')[0] for n, x in enumerate(q.extra)])
            for o in H[-1]: [o.data.materials.append(m[0]) for m in mats]; tri += sum(len(p.vertices)-2 for p in o.data.polygons) if len(o.data.polygons) < 5000 else 2*len(o.data.polygons)
        print(f'HIGH {tri} triangles, {len(parts)} parts, {k:.0f} pixels a metre, {time.time()-t0:.0f} s', flush=True)
        for m, g, ch, pb, em, o in mats:
            if what in ch: g.put(em.inputs[0], (ch[what],)*3+(1,) if isinstance(ch[what], float) else ch[what]); g.l(em.outputs[0], o.inputs[0])
            else: g.l(pb.outputs[0], o.inputs[0])
        if do == 'high': [bpy.data.objects.remove(o) for o in L]; bpy.ops.wm.save_as_mainfile(filepath=f'{OUT}/{name}.blend'); print(f'SAVED {time.time()-t0:.0f} s'); sys.exit(0)
        sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = {'colour': 16, 'roughness': 12, 'normal': 24, 'occlusion': 160*2048//px}[what]; sc.cycles.use_denoising = False; sc.cycles.seed = 1; w = bpy.data.worlds.new('w'); sc.world = w; w.light_settings.distance = .25
        if os.environ.get('PROPS_THREADS'): sc.render.threads_mode = 'FIXED'; sc.render.threads = int(os.environ['PROPS_THREADS'])
        im = bpy.data.images.new(what, px, px, float_buffer=False); im.colorspace_settings.name = 'sRGB' if what == 'colour' else 'Non-Color'; gm, t = nodes('game'); x = t.nodes.new('ShaderNodeTexImage'); x.image = im; t.nodes.active = x
        for o in L: o.data.materials.append(gm); o.data.polygons.foreach_set('material_index', np.zeros(len(o.data.polygons), np.int32)); o.hide_render = True
        b = sc.render.bake; b.use_selected_to_active = True; b.cage_extrusion = piece.get('CAGE', .010); b.max_ray_distance = max(.035, 2.5*b.cage_extrusion); b.margin = 4; b.margin_type = 'EXTEND'; b.use_clear = False
        one = next(((i, 1) for i, q in enumerate(parts) if q.extra), None); todo = [(o, H[i]) for i, o in enumerate(L[:len(parts)])]+([(L[len(parts)], [H[one[0]][-len(parts[one[0]].extra)]])] if one else [])
        for i, (o, src) in enumerate(todo):
            for q in sc.objects: q.select_set(False)
            o.hide_render = False; [q.select_set(True) for q in src]; o.select_set(True); bpy.context.view_layer.objects.active = o
            bpy.ops.object.bake(type={'normal': 'NORMAL', 'occlusion': 'AO'}.get(what, 'EMIT')); o.hide_render = True; print(f'BAKED {what} {i+1} of {len(todo)} {time.time()-t0:.0f} s', flush=True)
        im.filepath_raw = f'{OUT}/{name}_{what}.png'; im.file_format = 'PNG'; im.save(); json.dump(dict(piece=name, map=what, triangles_high=tri, pixels_a_metre=round(k), minutes=round((time.time()-t0)/60, 1), px=px, step=step), open(f'{OUT}/{name}_{what}.json', 'w'))
    else:
        for o in sc.objects: o.select_set(True)
        bpy.context.view_layer.objects.active = L[0]; bpy.ops.object.join(); o = bpy.context.object; o.name = o.data.name = name
        for n in ('suv', *ATTR): o.data.attributes.remove(o.data.attributes[n])
        m, t = nodes('M_'+name); g = G(t); out = g.n('ShaderNodeOutputMaterial'); pb = g.n('ShaderNodeBsdfPrincipled'); g.l(pb.outputs[0], out.inputs[0]); A = {}
        for q in ('colour', 'roughness', 'normal', 'occlusion'): A[q] = bpy.data.images.load(f'{OUT}/{name}_{q}.png')
        r, c = [np.empty(px*px*4, np.float32) for _ in range(2)]
        for q, v in (('roughness', r), ('occlusion', c)): A[q].colorspace_settings.name = 'Non-Color'; A[q].pixels.foreach_get(v)
        c = c.reshape(-1, 4); c[:, 1:3] = r.reshape(-1, 4)[:, 0:2]; orm = bpy.data.images.new(name+'_orm', px, px); orm.colorspace_settings.name = 'Non-Color'; orm.pixels.foreach_set(c.ravel()); orm.filepath_raw = f'{OUT}/{name}_orm.png'; orm.file_format = 'PNG'; orm.save()
        x = g.n('ShaderNodeTexImage'); x.image = A['colour']; g.l(x.outputs[0], pb.inputs['Base Color']); x = g.n('ShaderNodeTexImage'); x.image = orm; s = g.n('ShaderNodeSeparateColor'); g.l(x.outputs[0], s.inputs[0]); g.l(s.outputs[1], pb.inputs['Roughness']); g.l(s.outputs[2], pb.inputs['Metallic'])
        x = g.n('ShaderNodeTexImage'); x.image = A['normal']; A['normal'].colorspace_settings.name = 'Non-Color'; nm = g.n('ShaderNodeNormalMap'); g.l(x.outputs[0], nm.inputs['Color']); g.l(nm.outputs[0], pb.inputs['Normal'])
        ng = bpy.data.node_groups.new('glTF Material Output', 'ShaderNodeTree'); ng.interface.new_socket('Occlusion', in_out='INPUT', socket_type='NodeSocketFloat'); gn = g.n('ShaderNodeGroup'); gn.node_tree = ng; g.l(s.outputs[0], gn.inputs['Occlusion'])
        o.data.materials.clear(); o.data.materials.append(m); o.data.polygons.foreach_set('material_index', np.zeros(len(o.data.polygons), np.int32)); me = o.data; me.calc_loop_triangles(); T = [len(me.loop_triangles)]
        def save(objs, f, jpg):
            for q in sc.objects: q.select_set(q in objs)
            bpy.ops.export_scene.gltf(filepath=f, export_format='GLB', use_selection=True, export_apply=True, export_yup=True, export_tangents=True, export_image_format='JPEG' if jpg else 'AUTO', export_jpeg_quality=92)
        save([o], f'{OUT}/{name}.glb', True); far = []
        for i, sh in enumerate((.45, .16)):
            c = o.copy(); c.data = o.data.copy(); c.name = c.data.name = f'{name}_LOD{i+1}'; sc.collection.objects.link(c); w = c.modifiers.new('w', 'WELD'); w.merge_threshold = 1e-5; d = c.modifiers.new('d', 'DECIMATE'); d.ratio = sh; e = c.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh(); e.calc_loop_triangles(); T.append(len(e.loop_triangles)); far.append(c)
        save(far, f'{OUT}/{name}_far.glb', True); json.dump(dict(piece=name, triangles=T), open(f'{OUT}/{name}.json', 'w')); print('JOINED', name, T)
