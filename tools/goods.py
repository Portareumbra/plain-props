"""goods.py - what lies on a market stall: heaps of round goods, each one turned a little and touching its neighbours. Metres.
A piece names its colours itself: PAINT = (first colour, second colour, share of the paint, factor on the roughness)."""
import math, numpy as np
from fine import Part, Life, at, noise, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Lathe, soft

def turn(ax, a):
    """the matrix that turns by the angle a round the level axis `ax` (an angle too)"""
    x, y = math.cos(ax), math.sin(ax); K = np.array([[0, 0, y], [0, 0, -x], [-y, x, 0.]]); return np.eye(3)+math.sin(a)*K+(1-math.cos(a))*K @ K
def spin(a): c, s = math.cos(a), math.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
def places(d, rings=(2.05, 1.6, .7), lay=.78):
    """a heap in three layers: every upper one lies in the hollow of three below"""
    out = []; e = np.array([[1, 0], [.5, 3**.5/2]]); off = [(0, 0), (.5, 3**.5/6), (1, 3**.5/3)]
    for k, r in enumerate(rings):
        for i in range(-5, 6):
            for j in range(-5, 6):
                p = i*e[0]+j*e[1]+np.array(off[k])
                if np.hypot(*p) <= r: out.append((p[0]*d, p[1]*d, k*d*lay))
    return out
def one(line, o, M, seed, tone, detail=None, stem=None, shape=None, segs=9, around=16, life=None, wall=.004):
    """one fruit: `line` = its outline from the foot up; it is turned round its own middle and laid at o"""
    top = line[-1][1]; c = np.array([0, 0, top/2]); o = np.asarray(o, float); R = np.random.default_rng(seed); q = 1+R.normal(0, .035, 3)
    def put(p): p = p if shape is None else shape(p); return ((p-c)*q) @ M.T+o
    a, h = R.uniform(0, 6.3), R.uniform(0, .4)
    def skin(p, n): t = np.arctan2(p[:, 1], p[:, 0]); r = np.hypot(p[:, 0], p[:, 1]); return r*(.025*np.cos(2*t+a)+.018*np.cos(3*t+2*a))+(0 if detail is None else detail(p, t, r))+.0006*noise(p, 45, seed)
    P = [Lathe(soft(line, 3), wall, .010, seed, tone, life, form=put, ridges=0., segs=(segs, 2), around=around, back=.12, detail=skin)]
    cap = stem == 0; ln, r = stem or ((.005, .0046) if cap else (.006, .0048)); z = M @ np.array([0, 0, 1.]); x = M @ np.array([1., 0, 0]); y = np.cross(z, x); P.append(Part('cyl', (ln, r), at(tuple(z), tuple(x), tuple(y), tuple(put(np.array([[0, 0, line[-1][1]-(.0025 if cap else .002-ln*.30)]]))[0])), seed+1, mat='clay', life=life, edge=.001, around=8, tone=(tone[0]*(1 if cap else .55), 1.0), cracks=0)); return P
def heap(seed, line, d, tilt=.5, detail=None, stem=None, shape=None, rings=(2.05, 1.6, .7), life=None, segs=9, around=16, up=0, lay=.78):
    """d = how far the middles of two neighbours lie apart"""
    R = np.random.default_rng(seed); P = []; h = line[-1][1]
    t = np.linspace(0, 2*math.pi, 24, endpoint=False); Q = np.array([(r*math.cos(b), r*math.sin(b), z) for r, z in line for b in t]+[(0, 0, h+(stem or (.006,))[0]*.8)])      # the outline and the tip of the stem: the lowest of them stands on the ground
    for i, (x, y, z) in enumerate(places(d, rings, lay)):
        M = turn(R.uniform(0, 6.3), min(abs(R.normal(0, tilt)), 1.15)) @ spin(R.uniform(-.7, .7)); s = R.normal(0, .035*d, 2)
        low = -((Q-[0, 0, h/2]) @ M.T)[:, 2].min()-.0008+up; P += one(line, (x+s[0], y+s[1], z+(low if z == 0 else (low+d/2)/2-.03*d)), M, seed*100+3*i, (float(R.uniform(.78, 1.12)), float(R.uniform(.3, 1))), detail, stem, shape, segs, around, life)
    return P
def handled(seed, z): return Life(seed).add(GRIME, lambda w, n: .55*np.clip(1-w[:, 2]/z+.5*noise(w, 20, seed), 0, 1)).add(POLISH, lambda w, n: .5*np.clip(noise(w, 9, seed+1)*1.6, 0, 1)*(n[:, 2] > .2))
def round_line(r, h, dip=.0, base=.35):
    """a round fruit: r = half width, h = height, dip = how deep the hollow round the stem is"""
    L = [(r*base, 0), (r*.80, h*.10), (r*.98, h*.32), (r, h*.52), (r*.90, h*.76), (r*.62, h*.95), (r*.36, h)]; return L+([(r*.14, h-dip*.75), (.004, h-dip)] if dip else [(r*.14, h*1.015), (.004, h*1.02)])
def paint(g, c, tone, p):
    """the piece's own two colours over the clay, in soft clouds"""
    return g.mix(p[2], c, g.hsv(g.mix(g.ramp(g.noise(17, 4), .36, .66), p[0], p[1]), 1.0, tone))
