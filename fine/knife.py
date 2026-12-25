"""A working knife: forged blade with a single edge, wooden grip held by two pins, lying."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CAGE = 'wood_planks', 0, .004
Z = .0135
def parts():
    l = Life(108); l.rub([(-.11, 0, Z), (-.03, 0, Z)], .028, 1.0).add(GRIME, lambda w, n: .6*np.clip(1-np.abs(w[:, 0]+.005)/.014, 0, 1)).add(WEAR, lambda w, n: .9*np.clip((-w[:, 1]-.008)/.004, 0, 1)*(w[:, 0] > .01))
    l.drag((.07, 0, Z+.003), (1, .25, 0), (0, .009, 0), (0, 0, 1), 18, .04, (.0003, .0007), (.0001, .0002), .2)
    B = Bench(108, l)
    B.iron([(-.012, .001, Z), (.06, -.001, Z), (.145, .006, Z)], (0, 1, 0), lambda t: np.interp(t, [0, .08, .55, .8, .93, 1], [.020, .027, .030, .024, .012, .001]), lambda t: np.interp(t, [0, .8, 1], [.0050, .0032, .0010]), segs=60, cross=10, edge=.0009)
    B.iron([(-.122, 0, Z), (-.09, 0, Z), (-.04, 0, Z), (.004, 0, Z)], (0, 1, 0), lambda t: np.interp(t, [0, .12, .45, .85, 1], [.031, .025, .030, .022, .027]), .0195, segs=44, cross=8, mat='side', tone=(.70, .08), edge=.0085)
    B.hoop((.001, 0, Z), (1, 0, 0), .0112, .009, .0018, segs=30, over=.006, start=2.2)
    for x in (-.095, -.040): B.peg((x, 0, Z+.0103), (0, 0, 1), .0046, .006, )
    return B.P
