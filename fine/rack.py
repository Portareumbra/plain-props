"""A rack for drying fish: two pairs of crossed poles, a ridge, three lines of cord with loops."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid
WOOD, FOOT = 'wood_planks', .07
X, H = 1.9, 1.52
def life(): return Life(66).sun((.1, -.4, 1), .95).ground(.10, .85).rub([(-.3, 0, H), (.4, 0, H)], .05, .6)
def parts():
    l = life(); B = Bench(66, l, tone=(.62, .9), grey=(.25, .42)); u = B.u; P = {}
    for a in (-1, 1):
        for s in (-1, 1): B.pole((a*X/2+s*.018, s*.46, .0063), (a*X/2+s*.018, -s*.075, H+.15), .023, .0165, .010, 5, around=12, segs=18); q = B.P[-1]; P[a, s] = lambda t, q=q: q.warp(np.array([[(t-.5)*q.size[0], 0, 0]]))[0]
        c = (P[a, 1](.86)+P[a, -1](.86))/2
        for k in (-1, 1): r = Rope(turns(c+(k*.0, 0, -.012*k), (.0485, 0, 0), (0, .030+.004, .012*k), 4, (0, 0, .0085), .8, 20), .0040, 6600+a*3+k, .9); r.life = Life(5).add(BLEACH, lambda w, n: .4*np.clip(.5+noise(w, 20, 2), 0, 1)); B.add(r)
    zr = float(P[1, 1](.86)[2])+.052; B.pole((-X/2-.16, .004, zr), (X/2+.18, -.004, zr-.01), .0215, .0170, .014, 7, around=12, segs=26)
    for s, t in ((1, .55), (-1, .55), (1, .30)): b = [P[a, s](t)+np.array([0, s*.034, 0]) for a in (-1, 1)]; B.pole(b[0]-(.10, 0, 0), b[1]+(.10, 0, 0), .0155, .0125, .012, 5, around=10, segs=22); [B.add(Rope(turns(P[a, s](t)+np.array([0, s*.017, 0]), (.0285, 0, 0), (0, .040, 0), 3, (0, 0, .0080), .8, 18), .0036, 6620+a+int(t*100)*3+s*7, .85)) for a in (-1, 1)]
    for i, x in enumerate(np.linspace(-.78, .78, 9)): d = u(.10, .17); z = zr-.004*(x+.95)/1.9; r = Rope(soft([(x, .012, z+.024), (x-.004, -.024, z+.016), (x, -.027, z-.02), (x+.006, -.012, z-d*.6), (x+.004, .0, z-d), (x-.008, .008, z-d*.62), (x, .025, z-.02), (x+.003, .022, z+.012), (x, .0, z+.026)], 3), .0027, 6700+i, u(.8, 1.05)); r.life = Life(6).add(BLEACH, lambda w, n: .5*np.clip(.5+noise(w, 15, 2), 0, 1)); B.add(r)
    return B.P
