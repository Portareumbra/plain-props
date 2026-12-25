"""A wooden mallet: a short thick head of hard wood on a smooth handle, lying."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CAGE = 'wood_planks', 0, .012
Z = .050
def parts():
    l = Life(109); l.rub([(-.30, 0, Z), (-.21, 0, Z)], .035, 1.0).add(GRIME, lambda w, n: .5*np.clip(noise(w, 30, 2)*1.6, 0, 1)*(w[:, 0] > -.05))
    for a in (-1, 1):
        for _ in range(26): l.knock((l.R.normal(0, .022), a*.075, Z+l.R.normal(0, .022)), l.R.uniform(.006, .014), l.R.uniform(.0012, .0035))
        for _ in range(3): b = l.R.uniform(0, 6.283); v = np.array((.035*math.cos(b), a*.075, Z+.035*math.sin(b))); l.split(v, v-(0, a*.035, 0), .0010, .004, (math.cos(b), 0, math.sin(b)))
    B = Bench(109, l); P = [B.add(Part('cyl', (.15, .050), at((0, 1, 0), (1, 0, 0), (0, 0, -1), (0, 0, Z), 0, 0), 1091, mat='side', life=l, tone=(.72, .12), around=40, segs=14, rings=4, edge=.008, cracks=3, dents=14, shape=lambda th, t: 1+.04*np.exp(-((t-.5)/.28)**2)-.04+.012*np.cos(3*th)))]
    B.pole((-.31, 0, Z), (-.035, 0, Z), .0185, .0160, .001, 1, around=18, segs=26, tone=(.85, .06), edge=.006)
    B.pole((.040, 0, Z), (.062, 0, Z), .0135, .0135, 0, 0, around=14, segs=3, tone=(1.15, .05)); settle(B.P[0]); return B.P
