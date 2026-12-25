"""A carrier jar with a narrow neck, two tall handles and a knob foot, sealed with a clay stopper."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CLAY = 'wood_planks', .06, True
H = .66
def parts():
    l = Life(114); l.ground(.09, .9).add(BLEACH, lambda w, n: .5*np.exp(-((w[:, 2]-.20+.08*noise(w, 5, 3))/.07)**2)*np.clip(noise(w, 20, 4)*1.8+.2, 0, 1)).runs(H-.03, .24, .7, 30, DARK, lambda w, n: (w[:, 1] < 0)*1.0)
    for a in (-1, 1): l.rub([(0, a*.13, .53), (0, a*.13, .60)], .04, 1.0)
    for _ in range(18): a = l.R.uniform(-3.1, 3.1); z = l.R.uniform(.18, .40); l.scratch((.160*math.cos(a), .160*math.sin(a), z), (.160*math.cos(a+.25), .160*math.sin(a+.25), z+l.R.uniform(-.04, .04)), .0012, .0005, (math.cos(a), math.sin(a), 0))
    O = soft([(.040, 0), (.046, .012), (.040, .030), (.075, .085), (.130, .19), (.165, .30), (.162, .38), (.125, .455), (.066, .515), (.055, .57), (.057, .625), (.072, .640), (.073, H)], 3)
    P = [Lathe(O, .012, .040, 1141, (.92, .20), l, segs=(34, 12), around=48, bands=((.405, .418),), chips=((.6, 'rim', .014), (-2.0, 'foot', .012), (2.9, 'foot', .010)), ridges=.0010, pitch=.018)]
    for a in (-1, 1): handle(P, [(0, a*.062, .612), (0, a*.105, .628), (0, a*.132, .590), (0, a*.128, .505), (0, a*.110, .462)], .0125, 1142+a, l, side=(1, 0, 0), wide=1.35, thick=.85)
    P.append(Lathe(soft([(.056, .636), (.068, .656), (.042, .673), (.006, .677)], 3), .012, .648, 1145, (1.05, .9), l, segs=(10, 3), around=32, ridges=.0006)); return P
