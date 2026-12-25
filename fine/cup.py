"""A drinking cup on a low foot with two level handles."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CLAY, CAGE = 'wood_planks', 0, True, .006
def parts():
    l = Life(110)
    for a in (-1, 1): l.rub([(0, a*.085, .072), (0, a*.085, .072)], .025, 1.0)
    l.rub([(.070, -.02, .085), (.070, .02, .085)], .018, .8).spill([(-.05, .02, .084), (-.062, .03, .05), (-.035, .02, .025)], .008, .8).add(DARK, lambda w, n: .6*(np.hypot(w[:, 0], w[:, 1]) < .065)*np.clip((.060-w[:, 2])/.01+.5*noise(w, 40, 3), 0, 1)*(w[:, 2] > .02)).add(GRIME, lambda w, n: .5*np.clip(1-w[:, 2]/.015, 0, 1))
    O = soft([(.040, 0), (.042, .006), (.022, .012), (.016, .022), (.040, .032), (.068, .050), (.078, .072), (.079, .088)], 3)
    P = [Lathe(O, .005, .028, 1101, (.95, .02), l, segs=(30, 12), around=52, ridges=.0003, pitch=.006, bands=((.052, .074), (.0, .007)), chips=((2.4, 'rim', .007), (-1.0, 'foot', .006)))]
    for a in (-1, 1): handle(P, [(-.028, a*.071, .068), (-.022, a*.103, .074), (0, a*.112, .077), (.022, a*.103, .074), (.028, a*.071, .068)], .0058, 1102+a, l, side=(0, 0, 1.), tone=(.75, .02))
    return P
