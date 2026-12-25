"""A stone step, dressed with a point, hollowed by feet in the middle."""
import math, numpy as np
from fine import Life, noise
from stone import rock, sit
WOOD, FOOT, STONE, CAGE = 'wood_planks', .05, True, .012
def parts():
    l = Life(205).ground(.07, .85).rub([(-.22, -.15, .17), (.22, -.14, .17)], .10, 1.0).rub([(-.12, 0, .17), (.18, .03, .17)], .13, .6)
    l.knock((.55, -.19, .17), .045, .02).knock((-.38, -.19, .17), .022, .008).split((.28, -.20, .18), (.34, .06, .18), .0016, .007, (0, 0, 1)).drag((0, -.185, .09), (1, 0, .1), (0, 0, .05), (0, -1, 0), 14, .09, w=(.001, .003), fan=.3)
    def sag(q):
        o = q.copy(); g = np.exp(-(q[:, 0]/.27)**2)*np.clip(q[:, 2]/.085, 0, 1); o[:, 2] -= .020*g*np.clip(.65-q[:, 1]/.34, 0, 1); o[:, 2] += .004*noise(q, 5, 8); o[:, 1] += .004*noise(q, 6, 9); return o
    return sit([rock((1.20, .38, .18), (0, 0, .085), 701, l, cuts=12, deep=(.90, .995), lump=.016, flat=((0, -1), (0, 1), (2, -1)), tone=1.02, grey=.12, edge=.016, tool='peck', press=sag, grid=.04)])
