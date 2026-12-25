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
        s.k += 1; k = {'strip': int(s.use[s.k % 9]), 'dents': int(s.R.integers(6, 14)), 'cracks': int(s.R.integers(0, 3)), 'edge': .003, 'segs': max(3, int(size[0]/.06)), 'tool': 'adze', 'tone': (s.u(*s.tone), s.u(*s.grey)), 'wander': .0012, **k}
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
        return s.add(Part('box', (L, w0, t0), warp, s.k, wood=s.wood, mat='iron', life=s.life, segs=segs or max(4, int(L/.02)), **{'edge': min(.0016, t0*.3), 'cross': 1, **k}))
    def hoop(s, o, axis, r, w, t, segs=40, start=0.0, over=.03, **k):
        """an iron band round an axis, its ends lapped"""
        s.k += 1; o, axis = np.asarray(o, float), np.asarray(axis, float)/np.linalg.norm(axis); a = np.cross(axis, (0, 0, 1.) if abs(axis[2]) < .9 else (1., 0, 0)); a /= np.linalg.norm(a); b = np.cross(axis, a); L = 2*math.pi*r+over; rr = r+t/2
        def warp(p): th = -p[:, 0]/r+start; q = rr+p[:, 2]+np.clip((p[:, 0]-(L/2-over-.012))/.012, 0, 1)*t; return o+np.outer(q*np.cos(th), a)+np.outer(q*np.sin(th), b)+np.outer(p[:, 1], axis)
        return s.add(Part('box', (L, w, t), warp, s.k, wood=s.wood, mat='iron', life=s.life, edge=min(.001, t*.3), segs=segs, **k))
