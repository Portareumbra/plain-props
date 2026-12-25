"""A weaver's wooden sword to beat the threads down."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CAGE = 'wood_planks', 0, .005
Z = .0075
def parts():
    l = Life(107); l.rub([(-.27, 0, Z), (-.17, 0, Z)], .035, 1.0).rub([(-.10, -.026, Z), (.25, -.022, Z)], .012, .9, .0012)
    for x in np.linspace(-.08, .24, 28): l.scratch((x+l.R.uniform(-.004, .004), -.030, Z+.002), (x, -.012, Z+.004), .0006, .0006, (0, 0, 1))
    half = lambda x: np.interp((x+.16)/.46, [0, .1, .5, .85, .95, 1], [.015, .026, .029, .021, .010, .002])
    l.add(WEAR, lambda w, n: np.clip((np.abs(w[:, 1])-half(w[:, 0])+.007)/.005+.5*noise(w, 60, 8), 0, 1)*(w[:, 0] > -.14), .0009)
    l.add(RAW, lambda w, n: .30*np.clip(1-((2*((w[:, 0]/.034+.3*noise(w, 14, 5)) % 1)-1)**2)*1.6, 0, 1)*(w[:, 0] > -.14), .0006)
    for _ in range(40): x = l.R.uniform(-.14, .29); l.knock((x, l.R.choice([-1, 1])*half(x), Z), l.R.uniform(.003, .008), l.R.uniform(.0015, .0035))
    B = Bench(107, l)
    B.iron([(-.16, 0, Z), (.05, -.002, Z), (.30, .006, Z)], (0, 1, 0), lambda t: np.interp(t, [0, .1, .5, .85, .95, 1], [.030, .052, .058, .042, .020, .003]), lambda t: np.interp(t, [0, .8, 1], [.012, .009, .002]), segs=70, cross=10, mat='side', tone=(.82, .10), edge=.0028)
    B.iron([(-.155, 0, Z), (-.20, 0, Z), (-.265, 0, Z)], (0, 1, 0), lambda t: np.interp(t, [0, .2, .8, 1], [.028, .022, .025, .032]), .0145, segs=30, cross=6, mat='side', tone=(.72, .08), edge=.0065)
    return B.P
