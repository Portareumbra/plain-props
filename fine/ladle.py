"""A wooden ladle carved from one piece, lying."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CAGE = 'wood_planks', 0, .006
def parts():
    l = Life(125); l.rub([(-.27, 0, .08), (-.16, 0, .05)], .03, 1.0).add(DARK, lambda w, n: .75*np.clip(1-np.hypot(w[:, 0]-.06, w[:, 1])/.075+.3*noise(w, 40, 2), 0, 1)).add(WEAR, lambda w, n: .9*np.clip((w[:, 0]-.10)/.02, 0, 1)*(w[:, 2] > .035), .002)
    B = Bench(125, l)
    def hollow(p): o = p.copy(); e = np.hypot(p[:, 1], p[:, 2])/.062; top = np.clip(p[:, 0]/.026*2, 0, 1); o[:, 0] -= .037*np.clip(1-(e/.84)**4, 0, 1)*top; return o
    def dome(p): o = hollow(p); e = np.clip(np.hypot(p[:, 1], p[:, 2])/.062, 0, 1); bot = np.clip(-p[:, 0]/.026*2, 0, 1); o[:, 0] += .011*e**4*bot; o[:, 1:] *= (1-.30*bot*(e > .5)*np.clip((e-.5)*2, 0, 1))[:, None]*0+1; return o
    B.add(up(.062, .052, 0, 1251, l, xy=(.06, 0), tone=(.82, .1), form=dome, edge=.011, around=44, segs=5, rings=11, cracks=1))
    handle(B.P, [(.010, 0, .042), (-.05, 0, .040), (-.14, 0, .042), (-.22, 0, .070), (-.27, 0, .095), (-.29, 0, .088), (-.282, 0, .070)], .0105, 1252, l, mat='side', tone=(.82, .1), wide=1.35, thick=.9, swell=.5, around=16)
    return B.P
