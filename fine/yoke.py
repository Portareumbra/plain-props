"""A shoulder yoke for two loads: a shaped beam, hollowed for the neck, with a rope and a wooden hook at each end."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CAGE = 'wood_planks', 0, .008
def parts():
    l = Life(119); l.rub([(-.14, -.03, .03), (0, 0, .03), (.14, -.03, .03)], .06, 1.0).rub([(-.42, 0, .03), (-.34, 0, .03)], .03, .8).rub([(.34, 0, .03), (.42, 0, .03)], .03, .8).add(DARK, lambda w, n: .45*np.clip(noise(w, 15, 2)*1.5, 0, 1))
    B = Bench(119, l)
    b = B.iron([(-.60, .03, .022), (-.30, .005, .022), (-.10, -.045, .022), (0, -.055, .022), (.10, -.045, .022), (.30, .005, .022), (.60, .03, .022)], (0, 1, 0), lambda t: np.interp(t, [0, .04, .10, .5, .90, .96, 1], [.026, .040, .032, .090, .032, .040, .026]), lambda t: np.interp(t, [0, .5, 1], [.028, .042, .028]), segs=80, cross=8, mat='side', tone=(.80, .12), edge=.010)
    for a in (-1, 1):
        x = a*.565; B.add(Rope(turns((x, .028, .022), (0, .024, 0), (0, 0, .019), 3, (a*.008, 0, 0), .8, 26), .0042, 1191+a, .9))
        P = soft([(x, .05, .020), (x+a*.02, .13, .006), (x-a*.05, .22, .0055), (x-a*.01, .31, .0055), (x-a*.09, .36, .008)], 3); B.add(Rope(np.array(P), .0052, 1195+a, .9))
        e = x-a*.09; handle(B.P, [(e, .36, .012), (e-a*.05, .385, .012), (e-a*.10, .36, .012), (e-a*.085, .31, .012), (e-a*.055, .315, .012)], .011, 1197+a, l, mat='side', tone=(.85, .1), side=(0, 0, 1.), swell=.1)
    return B.P
