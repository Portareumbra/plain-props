"""A wooden mortar hollowed from one trunk, with its long pestle standing in it."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, BARK, CAGE = 'wood_planks', .05, False, .016
H, r = .50, .19
def parts():
    l = Life(116); l.ground(.08, .9).rub([(-.10, -.02, H), (.10, -.02, H)], .09, .7).add(WEAR, lambda w, n: .8*np.clip(1-np.abs(np.hypot(w[:, 0], w[:, 1])-.10)/.05, 0, 1)*(w[:, 2] > H-.15)*np.clip(.5+noise(w, 30, 3), 0, 1))
    l.add(DARK, lambda w, n: .7*(np.hypot(w[:, 0], w[:, 1]) < .12)*np.clip((H-.08-w[:, 2])/.05, 0, 1)*(w[:, 2] > .2))
    for a in (.7, 2.9, 4.4): d = np.array([math.cos(a), math.sin(a), 0]); l.split(d*r*.98+(0, 0, H), d*r*.98+(0, 0, H-l.R.uniform(.12, .24)), .0022, .012, d); l.split(d*r+(0, 0, H), d*r*.68+(0, 0, H), .0018, .010, (0, 0, 1))
    B = Bench(116, l)
    def hollow(p): o = p.copy(); e = np.hypot(p[:, 1], p[:, 2])/r; top = np.clip((p[:, 0]/H-.40)*12, 0, 1); o[:, 0] -= .24*np.clip(1-(e/.70)**4, 0, 1)*top; return o
    B.add(up(r, H, 0, 1161, l, wood=WOOD, tone=(.80, .20), form=hollow, edge=.010, around=56, segs=10, rings=14, dents=18, rough=1.3, shape=lambda th, t: (1-.17*np.exp(-((t-.45)/.20)**2))*(1+.020*np.cos(3*th+1))))
    a, b = np.array((.01, 0, H-.22)), np.array((.19, .05, 1.12)); d = (b-a)/np.linalg.norm(b-a); x = np.cross(d, (0, 1., 0)); x /= np.linalg.norm(x); L = float(np.linalg.norm(b-a))
    B.add(Part('cyl', (L, .036), at(d, x, np.cross(d, x), (a+b)/2), 1162, mat='side', life=l, tone=(.85, .10), around=28, segs=34, edge=.012, cracks=1, shape=lambda th, t: (1-.48*np.exp(-((t-.55)/.20)**4))*(1+.012*np.cos(2*th))))
    l.rub([tuple(a+d*L*.48), tuple(a+d*L*.64)], .045, 1.0); return B.P
