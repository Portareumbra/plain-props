"""A wooden netting needle wound with cord."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CAGE = 'wood_planks', 0, .004
Z = .0075
def parts():
    l = Life(104); l.rub([(-.04, 0, Z), (.05, 0, Z)], .03, 1.0).add(DARK, lambda w, n: .35*np.clip(.3+noise(w, 60, 3), 0, 1)).add(GRIME, lambda w, n: .5*np.clip((np.abs(w[:, 0])-.07)/.03, 0, 1))
    B = Bench(104, l); w = lambda t: np.interp(t, [0, .04, .10, .2, .8, .9, 1], [.0012, .008, .019, .026, .026, .019, .014])
    B.iron([(-.12, 0, Z), (.105, 0, Z)], (0, 1, 0), w, lambda t: np.interp(t, [0, .1, .9, 1], [.003, .0072, .0072, .006]), segs=60, cross=8, mat='side', tone=(.95, .12), edge=.0014)
    for a in (-1, 1): B.board((.034, .0062, .0066), (.118, a*.0065, Z), (1, a*.11, 0), (-a*.11, 1, 0), segs=8, cross=2, edge=.0018, cracks=0, dents=0, wander=0, tool=None, tone=(.95, .12), bow=0, twist=0)
    u = .0150; L = []
    for i in range(421): f = i/420; a = f*2*math.pi*21; x = -.070+.135*f+.0012*math.sin(a*3.1); g = lambda v: math.copysign(abs(v)**.35, v); L.append((x, u*g(math.cos(a))+.006*math.sin(a)*0, Z+.0056*g(math.sin(a))))
    B.add(Rope(np.array(L), .0016, 1042, 1.05))
    B.add(Rope(np.array(soft([L[-1], (.07, .03, .002), (.03, .05, .0017), (-.05, .042, .0017), (-.10, .06, .0017), (-.13, .045, .0017)], 3)), .0016, 1043, 1.05)); return B.P
