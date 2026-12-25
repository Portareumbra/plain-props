"""A wooden hay fork with three tines, shaped from a forked branch, lying."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CAGE = 'wood_planks', 0, .008
def parts():
    l = Life(118); l.rub([(-.70, 0, .02), (-.55, 0, .02)], .04, 1.0).rub([(-.10, 0, .02), (.08, 0, .02)], .04, 1.0).add(GRIME, lambda w, n: .7*np.clip((w[:, 0]-.55)/.2, 0, 1)*np.clip(.3+noise(w, 25, 3), 0, 1)).add(WEAR, lambda w, n: np.clip((w[:, 0]-.72)/.06, 0, 1))
    B = Bench(118, l); B.pole((-.78, 0, .022), (.38, 0, .024), .0180, .0215, .010, 3, around=18, segs=40, tone=(.80, .18))
    handle(B.P, [(.35, 0, .024), (.50, 0, .024), (.66, -.004, .030), (.82, -.008, .060)], .0145, 1181, l, mat='side', tone=(.9, .1), swell=.0, around=14)
    for a in (-1, 1): handle(B.P, [(.36, a*.008, .024), (.44, a*.060, .024), (.55, a*.096, .028), (.70, a*.108, .042), (.80, a*.112, .064)], .0125, 1182+a, l, mat='side', tone=(.9, .1), swell=.1, around=14)
    B.add(Rope(turns((.385, 0, .024), (0, .031, 0), (0, 0, .019), 6, (.0075, 0, 0), .8, 30), .0036, 1185, .75)); return B.P
