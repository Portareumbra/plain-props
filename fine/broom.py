"""A besom of twigs bound round a grown stick."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CAGE = 'wood_planks', 0, .014
rad = lambda z: np.interp(z, [0, .05, .16, .28, .34, .40], [.092, .086, .060, .034, .027, .022])
def parts():
    l = Life(101); l.rub([(0, 0, .92), (0, 0, 1.06)], .05, 1.0).rub([(0, 0, .60), (0, 0, .76)], .05, .8).add(GRIME, lambda w, n: .8*np.clip(1-w[:, 2]/.12+.6*noise(w, 25, 2), 0, 1)).add(DARK, lambda w, n: .5*np.clip(1-w[:, 2]/.05, 0, 1))
    B = Bench(101, l); R = np.random.default_rng(101)
    S = Lathe([(float(rad(z)), float(z)) for z in (0, .02, .08, .16, .24, .30, .36, .40)], .012, .03, 1011, (.9, .75), l, 'straw', segs=(22, 6), around=40)
    A = []
    for i in range(520):
        a = R.uniform(0, 6.283); q = math.sqrt(R.uniform(.02, 1.0)); z = np.linspace(R.uniform(-.004, .05) if R.random() < .8 else .08, .40, 14); b = R.normal(0, .09); e = R.normal(0, .004)
        rr = rad(z)*q+e*np.exp(-z/.06); aa = a+b*(1-z/.4); A.append((np.stack([rr*np.cos(aa), rr*np.sin(aa), np.maximum(z, 0)], 1), R.uniform(.0016, .0030)))
    S.over = [Strands(A, 1012, (.9, .75), l, around=7)]; P = [S, B.pole((0, 0, .30), (.006, .004, 1.36), .0175, .0160, .007, 3, around=18, segs=30, tone=(.8, .15))]
    for i, z in enumerate((.335, .292)): r = float(rad(z))+.0022; P.append(Rope(turns((0, 0, z), (r, 0, 0), (0, r, 0), 4, (0, 0, .0062), 1.0, 30), .0034, 1013+i, .8))
    return P
