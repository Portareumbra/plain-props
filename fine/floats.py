"""Net floats: round discs of light wood strung on a cord, lying in a loose bend."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CAGE = 'wood_planks', 0, .006
def parts():
    l = Life(127); l.add(DARK, lambda w, n: .7*np.clip(noise(w, 12, 2)*1.5+.1, 0, 1)).add(BLEACH, lambda w, n: .6*np.clip(noise(w, 9, 3)*1.6, 0, 1)*(w[:, 2] > .02)).add(GRIME, lambda w, n: .5*np.clip(noise(w, 30, 4)*1.8, 0, 1))
    for _ in range(30): l.knock((l.R.uniform(-.4, .4), l.R.uniform(-.15, .15), l.R.uniform(0, .07)), l.R.uniform(.006, .013), .0022)
    B = Bench(127, l); R = np.random.default_rng(127); path = lambda s: np.array((-.40+.80*s, .11*math.sin(s*5.2), .034)); pts = [tuple(path(-.09)-(0, 0, .030))]
    for i in range(9):
        s = (i+.5)/9; p = path(s); d = path(s+.01)-path(s-.01); d /= np.linalg.norm(d); x = np.cross(d, (0, 0, 1.)); r = R.uniform(.030, .037)
        q = B.add(Part('cyl', (R.uniform(.024, .034), r), at(d, x, np.cross(d, x), (p[0], p[1], r), R.uniform(-.002, .002), 0), 1271+i, mat='side', life=l, tone=(R.uniform(.75, 1.15), R.uniform(.05, .4)), around=30, segs=3, rings=4, edge=.008, cracks=1, shape=lambda th, t: 1+.04*np.cos(2*th)+.02*np.cos(5*th)))
        pts += [(p[0]-d[0]*.030, p[1]-d[1]*.030, r), (p[0], p[1], r), (p[0]+d[0]*.030, p[1]+d[1]*.030, r)]
        if i < 8: m = path((i+1)/9); pts.append((m[0], m[1], .006))
    pts.append(tuple(path(1.09)-(0, 0, .030))); B.add(Rope(np.array(soft(pts, 2)), .0042, 1281, .8)); return B.P
