"""shapes.py - the joiner's and the smith's words for the fine pieces: boards, pegs, forged bars and blades, hoops, wheels. Metres."""
import math, numpy as np
from fine import Part, at, stick, noise
class Bench:
    """collects the parts of one piece; every board gets its own strip of the scan, tone and small faults"""
    def __init__(s, seed, life, wood='wood_planks', tone=(.62, 1.0), grey=(.05, .30)): s.R = np.random.default_rng(seed); s.P = []; s.life = life; s.k = seed*100; s.wood = wood; s.tone = tone; s.grey = grey; s.use = list(s.R.permutation(9))
    def u(s, a, b): return float(s.R.uniform(a, b))
    def add(s, p): s.P.append(p); return p
    def board(s, size, o, x, y, bow=.0014, twist=.35, **k):
        """length along x, width along y, middle at o"""
        s.k += 1; k = {'strip': int(s.use[s.k % 9]), 'dents': int(s.R.integers(6, 14)), 'cracks': int(s.R.integers(0, 3)), 'edge': .003, 'segs': max(3, int(size[0]/.06)), 'tool': 'adze', 'tone': (s.u(*s.tone), s.u(*s.grey)), 'wander': .0012, 'back': .75, **k}
        return s.add(Part('box', size, at(x, y, np.cross(x, y), o, s.u(-bow, bow), s.u(-twist, twist), size[0]), s.k, wood=s.wood, life=s.life, **k))
    def pole(s, a, b, r0, r1, bow=.004, knots=2, **k): s.k += 1; return s.add(stick(a, b, r0, r1, s.k, bow, knots, **{'wood': s.wood, 'tool': 'knife', 'life': s.life, 'tone': (s.u(*s.tone), s.u(*s.grey)), **k}))
    def peg(s, o, d, r=.008, long=.02, **k):
        """a wooden peg, cut off nearly flush; o = the middle of its head, d = the way it looks"""
        s.k += 1; d = np.asarray(d, float)/np.linalg.norm(d); x = np.cross(d, (0, 0, 1.) if abs(d[2]) < .9 else (1., 0, 0)); a = s.u(0, 6); f = at(d, x, np.cross(d, x), np.asarray(o, float)-d*long/2); sh = lambda th, t: 1+.07*np.cos(4*th+a)+.03*np.cos(3*th)
        return s.add(Part('cyl', (long, r), f, s.k, wood=s.wood, mat='plank', shape=sh, edge=.0012, around=9, segs=1, cracks=0, dents=1, life=s.life, tone=(s.u(.5, .8), .1), **k))
    def iron(s, line, side, w, t, segs=None, **k):
        """a forged bar or blade along a line; `side` is the way its width goes. w, t = width and thickness, numbers or functions of the place 0 to 1"""
        s.k += 1; Q = np.array(line, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; L = d[-1]; n = max(2, len(Q)*6); g = np.linspace(0, L, n+1); C = np.stack([np.interp(g, d, Q[:, i]) for i in range(3)], 1)
        for _ in range(3 if len(Q) > 2 else 0): C[1:-1] = (C[:-2]+2*C[1:-1]+C[2:])/4
        T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); S = np.asarray(side, float); S = S-(T@S)[:, None]*T; S /= np.linalg.norm(S, axis=1, keepdims=True); N = np.cross(T, S); W = w if callable(w) else (lambda q: q*0+w); H = t if callable(t) else (lambda q: q*0+t); q = np.linspace(0, 1, 60); w0, t0 = float(np.max(W(q))), float(np.max(H(q))); lerp = lambda A, x: np.stack([np.interp(x, g, A[:, i]) for i in range(3)], 1); sd = s.k
        def warp(p): x = p[:, 0]+L/2; a = np.clip(x/L, 0, 1); f = np.stack([a*L, a*0, a*0], 1); return lerp(C, x)+lerp(S, x)*(p[:, 1]*W(a)/w0*(1+.025*noise(f, 30, sd)))[:, None]+lerp(N, x)*(p[:, 2]*H(a)/t0)[:, None]
        return s.add(Part('box', (L, w0, t0), warp, s.k, wood=s.wood, life=s.life, segs=segs or max(4, int(L/.02)), **{'mat': 'iron', 'tone': (1, .85), 'edge': min(.0016, t0*.3), 'cross': 1, **k}))
    def hoop(s, o, axis, r, w, t, segs=40, start=0.0, over=.03, **k):
        """an iron band round an axis, its ends lapped"""
        s.k += 1; o, axis = np.asarray(o, float), np.asarray(axis, float)/np.linalg.norm(axis); a = np.cross(axis, (0, 0, 1.) if abs(axis[2]) < .9 else (1., 0, 0)); a /= np.linalg.norm(a); b = np.cross(axis, a); L = 2*math.pi*r+over; rr = r+t/2
        def warp(p): th = -p[:, 0]/r+start; q = rr+p[:, 2]+np.clip((p[:, 0]-(L/2-over-.012))/.012, 0, 1)*t; return o+np.outer(q*np.cos(th), a)+np.outer(q*np.sin(th), b)+np.outer(p[:, 1], axis)
        return s.add(Part('box', (L, w, t), warp, s.k, wood=s.wood, life=s.life, segs=segs, **{'mat': 'iron', 'edge': min(.001, t*.3), **k}))
class Tilted:
    """the life of a piece that stands inclined: its events are written down in the level position"""
    def __init__(s, life, M, c): s.l, s.M, s.c = life, np.asarray(M, float), np.asarray(c, float)
    def apply(s, w, n): return s.l.apply((w-s.c)@s.M+s.c, n@s.M)
def tilt(parts, a, c, life):
    """turns finished parts by the angle a (radians, front down) round the Y axis through c"""
    M = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]); c = np.asarray(c, float); T = Tilted(life, M, c)
    for q in parts:
        if hasattr(q, 'warp'): q.warp = lambda p, f=q.warp: (f(p)-c)@M.T+c
        if hasattr(q, 'line'): q.line = (q.line-c)@M.T+c
        if q.life is life: q.life = T
def wheel(B, c, r, n=10, m=5, hub=(.078, .25), fell=(.072, .052), spoke=.0165, tyre=.048, new=3, turn=.2):
    """a spoked wheel with its axis along Y: m rim pieces, n spokes, a turned nave with two bands, an iron tyre nailed on"""
    c = np.asarray(c, float); hr, hl = hub; fw, ft = fell; tt = .0065 if tyre else 0; rm = r-tt-fw/2; y = np.array([0, 1., 0]); e = lambda a: np.array([math.cos(a), 0, math.sin(a)])
    for i in range(m):
        a0 = turn+2*math.pi*i/m; L = 2*math.pi*rm/m-.0016
        def warp(p, a0=a0, o=B.u(-.0012, .0012)): t = a0+p[:, 0]/rm; q = rm+p[:, 1]; return c+np.stack([q*np.cos(t), p[:, 2]+o, q*np.sin(t)], 1)
        B.k += 1; B.add(Part('box', (L, fw, ft), warp, B.k, wood=B.wood, strip=int(B.use[i]), tone=(B.u(.66, .92), B.u(.1, .3)), edge=.003, segs=max(8, int(L/.05)), cross=1, life=B.life, tool='adze', cracks=1, dents=10, splits=[(L/2, B.u(-.015, .015), L/2-B.u(.06, .13), .0015, .009)]))
    for i in range(n): a = turn+2*math.pi*(i+.5)/n; w = B.u(-.006, .006); B.pole(c+e(a)*hr*.80, c+e(a)*(rm-fw*.35)+y*w*.3, spoke*1.08, spoke*.86, .0012, 1 if i % 3 else 0, around=12, segs=5, dents=5, **({'tone': (1.28, .06)} if i == new else {}))
    sh = lambda th, t: (.70+.30*np.exp(-(np.abs(t-.5)/.27)**4))*(1+.006*np.cos(3*th)); B.k += 1
    B.add(Part('cyl', (hl, hr), at(y, (1, 0, 0), (0, 0, -1.), c), B.k, wood=B.wood, mat='side', shape=sh, edge=.005, around=28, segs=12, rings=2, life=B.life, tone=(.62, .12), cracks=0, dents=10, tool='knife'))
    for a in (-1, 1): B.hoop(c+y*a*hl*.36, y, hr*float(sh(0, .5+a*.36))-.0006, .024, .0036, segs=28, over=.02, start=1.3*a)
    if tyre: b = B.hoop(c, y, r-tt, tyre, tt, segs=64, over=.05, start=.7, tone=(1, .6)); L = b.size[0]; [__import__('fine').nail(b, L*(k/9.-.46), .004*(-1)**k, 1, 9900+B.k+k, .0068) for k in range(9)]

# ---- turned and woven things
from fine import make, LONG
def soft(L, n=3):
    """a line of few points made smooth, its ends kept"""
    P = np.array(L, float)
    for _ in range(n): Q = np.empty((2*len(P)-2, P.shape[1])); Q[0::2] = .75*P[:-1]+.25*P[1:]; Q[1::2] = .25*P[:-1]+.75*P[1:]; P = np.vstack([P[:1], Q, P[-1:]])
    return P
def resample(P, n):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, d[-1], n+1); return np.stack([np.interp(t, d, P[:, i]) for i in range(P.shape[1])], 1)
class Lathe:
    """a hollow vessel turned on the wheel. line = its outside from the foot up, (radius, height); wall and floor = thickness.
    ridges = the potter's fingers; chips = [(angle, 'rim' or 'foot', size)]; bands = [(from, to)] painted heights; form = what both models get, detail(points, normals) = depth of the high one"""
    def __init__(s, line, wall, floor, seed, tone=(1, 0), life=None, mat='clay', form=None, ridges=.0007, pitch=.011, chips=(), bands=(), segs=(18, 9), around=40, back=.55, at=(0, 0, 0), turn=None, void=False, detail=None):
        s.__dict__.update(locals()); s.extra = []; s.over = None; s.fine = 1.0; O = resample(np.array(line, float), 400); T = np.gradient(O, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); N = np.stack([T[:, 1], -T[:, 0]], 1); I = O-N*wall; k = O[:, 1] > floor; I = I[(I[:, 1] > floor) & (I[:, 0] > .004) & k][::-1]
        e = np.linspace(0, math.pi, 14)[1:-1]; c = (O[-1]+I[0])/2; h = (O[-1]-I[0])/2; v = T[-1]*np.linalg.norm(h); lip = c+np.outer(np.cos(e), h)+np.outer(np.sin(e), v); m = len(lip)//2; f = O[0]; b = min(.004, f[0]*.2)
        s.Z = {'foot': np.vstack([[0, f[1]], [f[0]-b, f[1]]]), 'out': np.vstack([[f[0]-b, f[1]], [f[0]-b*.3, f[1]+b*.3], O[O[:, 1] > f[1]+b], lip[:m+1]]), 'in': np.vstack([lip[m:], I, [I[-1][0]-min(.012, I[-1][0]*.3), floor]]), 'floor': np.vstack([[I[-1][0]-min(.012, I[-1][0]*.3), floor], [0, floor]])}
        s.tone = (tone[0], float(tone[1])); s.R = np.random.default_rng(seed)
    def warp(s, p): return p
    def mesh(s, step, high, name):
        V, F, U, X, S, M, K, isl = [], [], [], [], [], [], [], []; n = 0; rm = max(s.Z['out'][:, 0]); top = s.Z['out'][-1][1]; sec = max(1, math.ceil(2*math.pi*rm/LONG)); A = sec*math.ceil(s.around/sec)
        for z, L in s.Z.items():
            ln = np.linalg.norm(np.diff(L, axis=0), axis=1).sum(); q = max(2, int(ln/step)) if high else {'out': s.segs[0], 'in': s.segs[1]}.get(z, 1); P = resample(L, q); a = max(A, int(2*math.pi*rm/step)) if high else A; T = np.gradient(P, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-12); N = np.stack([T[:, 1], -T[:, 0]], 1); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
            for i in range(1 if high or z in ('foot', 'floor') else sec):
                m = 1 if high or z in ('foot', 'floor') else sec; j = np.arange(i*a//m, (i+1)*a//m+1); th = 2*math.pi*(j % a)/a; tu = 2*math.pi*j/a; c, d = np.cos(th), np.sin(th); G = np.stack([P[:, :1]*c, P[:, :1]*d, np.broadcast_to(P[:, 1:], (len(P), len(j)))], -1); Q = np.stack([N[:, :1]*c, N[:, :1]*d, np.broadcast_to(N[:, 1:], (len(P), len(j)))], -1); b0 = G.reshape(-1, 3); N3 = Q.reshape(-1, 3); C = np.zeros((len(b0), 7), np.float32); st = np.zeros(len(b0), np.float32); o = b0.copy(); sd = s.seed*13
                if high and not s.void:
                    H = np.broadcast_to(t[:, None], G.shape[:2]).ravel(); an = np.broadcast_to(th, G.shape[:2]).ravel(); y = (H/s.pitch+an/2/math.pi+.35*noise(b0, 7, sd)); D = s.ridges*(np.abs((y % 1)*2-1)**.7-.5)*(z in ('out', 'in'))*(1.7 if z == 'in' else 1)*np.clip(.55+noise(b0, 5, sd+1), .1, 1.4)+.0010*noise(b0, 9, sd+2)+.00030*noise(b0, 60, sd+3)+.00012*noise(b0, 260, sd+4)
                    pit = np.clip(noise(b0, 130, sd+5)-.62, 0, 1)*3; D = D-.0010*pit
                    for ca, wh, r in s.chips:
                        cz = top if wh == 'rim' else s.Z['out'][0][1]; rr = s.Z['out'][-1][0] if wh == 'rim' else s.Z['out'][0][0]; w = np.linalg.norm((b0-[rr*math.cos(ca), rr*math.sin(ca), cz])*[1, 1, 1.25], axis=1)/r*(1+.35*noise(b0, 45, sd+7)); k = np.clip((1-w)*5, 0, 1); D = D-k*np.clip(1-w*w, 0, 1)**.5*r*.42; C[:, RAW_] = np.maximum(C[:, RAW_], k)
                    if z == 'out':
                        for lo, hi in s.bands: hh = b0[:, 2]+.0022*noise(b0, 11, sd+8)+.0012*np.sin(3*an+lo*90); st = np.maximum(st, np.clip((hh-lo)/.0016, 0, 1)*np.clip((hi-hh)/.0016, 0, 1))
                    if s.detail is not None: D = D+s.detail(b0, N3)
                    o = o+N3*D[:, None]
                w = o if s.form is None else s.form(o.astype(np.float64))
                if high and s.life is not None and not s.void: C2, D2 = s.life.apply(w, N3); raw = C[:, RAW_].copy(); C = C2; C[:, RAW_] = np.maximum(C[:, RAW_], raw); w = w+N3*D2[:, None]; st = st*(1-raw)
                i4 = np.arange(len(P)*len(j)).reshape(len(P), len(j)); f = np.stack([i4[:-1, :-1], i4[1:, :-1], i4[1:, 1:], i4[:-1, 1:]], -1).reshape(-1, 4)
                if (np.cross(w[f[:, 2]]-w[f[:, 0]], w[f[:, 3]]-w[f[:, 1]])*N3[f].mean(1)).sum() < 0: f = f[:, ::-1]
                if z in ('foot', 'floor'): r = max(P[:, 0]); uv = np.stack([b0[:, 0]*(1 if z == 'floor' else -1)+r, b0[:, 1]+r], 1); sz = (2*r, 2*r)
                else: g = 1 if z == 'out' else -1; W = (tu[-1]-tu[0])*rm; uv = np.stack([np.broadcast_to((tu-tu[0])*rm if g > 0 else W-(tu-tu[0])*rm, G.shape[:2]).ravel(), np.broadcast_to(t[:, None] if g > 0 else t[:, None], G.shape[:2]).ravel()], 1); sz = (W, ln)
                loc = b0+np.array([s.seed*.731 % 7, s.seed*.377 % 5, s.seed*.173 % 3]); cv = C[:, 6] if not s.void else np.ones(len(b0)); V.append(w); F.append(f+n); U.append(uv); X.append(uv); S.append(np.concatenate([np.stack([cv*0, cv, st], 1), C[:, :6], loc, loc*0], 1).astype(np.float32)); M.append(np.full(len(f), {'clay': 5, 'straw': 4, 'iron': 2}[s.mat])); K.append(np.round(b0*2e5).astype(np.int64)); isl.append(({'out': 'side', 'in': 'sideb', 'foot': 'sidebf', 'floor': 'sidebg'}[z]+str(i), n, n+len(b0), sz)); n += len(b0)
        return make(name, *[np.concatenate(q) for q in (V, F, U, X, S, M, K)], s.tone), isl
RAW_ = 3
class Strands:
    """many rods or straws, only for a high model: lines = [(points, radius)], flat = height against width, wide = the way the width goes, for flat ones"""
    def __init__(s, lines, seed, tone=(1, 0), life=None, flat=1.0, wide=None, around=9, mat=4): s.__dict__.update(locals()); s.extra = []; s.over = None
    def mesh(s, step, high, name):
        V, F, U, S, K = [], [], [], [], []; n = 0; m = s.around; a = np.linspace(0, 2*math.pi, m, endpoint=False); R = np.random.default_rng(s.seed)
        for q, (P, r) in enumerate(s.lines):
            P = np.asarray(P, float); r = np.broadcast_to(r, len(P)).astype(float); T = np.gradient(P, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9); w = np.array(s.wide if s.wide is not None else (0, 0, 1.), float); w = np.broadcast_to(w, P.shape) if w.ndim == 1 else w; bad = np.abs((T*w).sum(1)) > .97; w = np.where(bad[:, None], (.7, .7, 0), w); B = w-(w*T).sum(1)[:, None]*T; B /= np.linalg.norm(B, axis=1, keepdims=True); N = np.cross(T, B); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; u = R.uniform(0, 50)
            rr = r*(1+.07*noise(np.stack([t+u, t*0+q, t*0], 1), 26, s.seed)); D = B[:, None]*np.cos(a)[None, :, None]+N[:, None]*np.sin(a)[None, :, None]*s.flat; pt = P[:, None]+rr[:, None, None]*D; pt = np.concatenate([P[:1, None]+np.zeros((1, m, 3)), pt, P[-1:, None]+np.zeros((1, m, 3))]); k = len(pt); W = pt.reshape(-1, 3); i = np.arange(k*m).reshape(k, m); j = np.roll(i, -1, 1); f = np.stack([i[:-1], j[:-1], j[1:], i[1:]], -1).reshape(-1, 4)
            nn = np.concatenate([D[:1], D, D[-1:]]).reshape(-1, 3); nn = nn/np.linalg.norm(nn, axis=1, keepdims=True); C = s.life.apply(W, nn)[0] if s.life is not None else np.zeros((len(W), 7)); tt = np.r_[t[0], t, t[-1]]; e = np.linalg.norm(np.cross(W[f[:, 2]]-W[f[:, 0]], W[f[:, 3]]-W[f[:, 1]]), axis=1) > 0
            if (np.cross(W[f[:, 2]]-W[f[:, 0]], W[f[:, 3]]-W[f[:, 1]])*nn[f].mean(1)).sum() < 0: f = f[:, ::-1]
            loc = np.stack([np.repeat(tt, m)+u, np.tile(np.cos(a), k)*float(r.mean())+q*.37 % 3, np.full(k*m, R.uniform(0, 9))], 1); V.append(W); F.append(f+n); U.append(np.stack([np.repeat(tt, m), np.tile(a, k)], 1)); S.append(np.concatenate([np.stack([C[:, 0]*0, C[:, 6], C[:, 0]*0], 1), C[:, :6], loc, loc*0], 1)); ks = np.stack([np.full(k*m, q), np.repeat(np.arange(k), m), np.tile(np.arange(m), k)], 1); K.append(ks); n += k*m
        F = np.concatenate(F); return make(name, np.concatenate(V), F, np.concatenate(U), np.concatenate(U), np.concatenate(S).astype(np.float32), np.full(len(F), s.mat), np.concatenate(K), s.tone), []
def weave(rad, heights, ns, rr, amp, R, wob=.0008, tail=.012, step=.0035):
    """rows of willow laid in and out round ns uprights: rad(height, angle) = middle of the wall. each row begins and ends somewhere, its ends stick out"""
    out = []
    for k, h in enumerate(heights):
        a0 = R.uniform(0, 6.28); r0 = float(rad(h, 0)); n = max(60, int(2*math.pi*r0/step)); a = np.linspace(a0, a0+2*math.pi*1.03, n); p = np.linspace(0, 1, n); s = R.uniform(0, 50); q = np.stack([a*2, a*0+k, a*0], 1); e = tail*(np.exp(-p/.012)+np.exp(-(1-p)/.012))*(R.random() < .35)
        r = rad(h, a)+amp*np.cos(ns/2*a+(k % 2)*math.pi)+wob*noise(q, 3, k)+e; z = h+wob*1.3*noise(q, 2, k+500)+.35*rr*np.sin(a*ns/2+s); out.append((np.stack([r*np.cos(a), r*np.sin(a), z], 1), rr*R.uniform(.86, 1.12)*np.clip(np.minimum(p, 1-p)*60+.35, 0, 1)))
    return out
def braid(line, r, seed, n=3, pitch=6.5):
    """rods laid round each other along a closed or open line: for rims and handles"""
    P = np.asarray(line, float); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; B = np.cross(T, (0, 0, 1.)); bad = np.linalg.norm(B, axis=1) < .15; B[bad] = np.cross(T[bad], (0, 1., 0)); B /= np.linalg.norm(B, axis=1, keepdims=True); N = np.cross(B, T); w = r*.56; t = 2*math.pi*np.round(d[-1]/(pitch*r))*d/d[-1]
    return [(P+w*(np.cos(t+2*math.pi*j/n)[:, None]*B+np.sin(t+2*math.pi*j/n)[:, None]*N), r*.52) for j in range(n)]

def handle(P, C, r, seed, life=None, mat='clay', wide=1.0, thick=1.0, side=(0, 1., 0), swell=.35, tone=(.95, .12), around=12, segs=None, **k):
    """a round or flat bar along the curve C (points), thicker where it joins; added to the list of parts P"""
    C = soft(C, 3); L = float(np.linalg.norm(np.diff(C, axis=0), axis=1).sum()); C = resample(C, 80); g = np.linspace(0, 1, len(C)); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); S = np.asarray(side, float); S = S-(T@S)[:, None]*T; S /= np.linalg.norm(S, axis=1, keepdims=True); N = np.cross(T, S); f = lambda A, x: np.stack([np.interp(x, g, A[:, i]) for i in range(3)], 1)
    q = Part('cyl', (L, r), None, seed, mat=mat, edge=min(.003, r*.35), around=around, segs=segs or max(8, int(L/.012)), tone=tone, life=life, cracks=0, **k)
    def warp(p): x = np.clip(p[:, 0]/L+.5, 0, 1); m = 1+swell*(2*np.abs(x-.5))**6; return f(C, x)+f(S, x)*(p[:, 1]*m*wide)[:, None]+f(N, x)*(p[:, 2]*m*thick)[:, None]
    q.warp = warp; P.append(q); return q
def up(r, L, z, seed, life, mat='side', xy=(0, 0), **k):
    """a round part standing upright: its axis goes up from z to z+L"""
    return Part('cyl', (L, r), at((0, 0, 1), (1, 0, 0), (0, 1, 0), (xy[0], xy[1], z+L/2)), seed, mat=mat, life=life, **k)
