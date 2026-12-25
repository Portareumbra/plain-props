"""A door sill: one long stone, worn where one steps over it, with the two sockets of the door posts."""
import math, numpy as np
from fine import Life, noise
from stone import rock, sit
WOOD, FOOT, STONE, CAGE = 'wood_planks', .04, True, .012
def parts():
    l = Life(206).ground(.05, .8).rub([(-.18, -.10, .12), (.16, .08, .12)], .13, 1.0)
    for a in (-1, 1):
        l.ring((a*.50, .03, .12), .038, amount=1.0).knock((a*.50, .03, .12), .032, .028).add(4, lambda w, n, a=a: np.clip(1.4-np.hypot(w[:, 0]-a*.50, w[:, 1]-.03)/.028, 0, 1)*(w[:, 2] > .05), 0, .1)
    l.scratch((-.50, .075, .12), (-.44, -.05, .12), .006, .002, (0, 0, 1), .02)
    def sag(q):
        o = q.copy(); o[:, 2] -= .016*np.exp(-(q[:, 0]/.26)**2)*np.clip(q[:, 2]/.06, 0, 1); o[:, 2] += .003*noise(q, 6, 18); o[:, 1] += .004*noise(q, 5, 19); return o
    return sit([rock((1.30, .32, .13), (0, 0, .060), 801, l, cuts=12, deep=(.90, .995), lump=.012, flat=((0, -1), (0, 1), (2, -1)), tone=.95, grey=.22, edge=.014, tool='peck', press=sag, grid=.04)])
