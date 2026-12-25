"""Two kerb stones, roughly dressed, their ends flat so that they join."""
import math, numpy as np
from fine import Life, noise
from stone import rock, sit
WOOD, FOOT, STONE, CAGE = 'wood_planks', .07, True, .012
def parts():
    l = Life(203).ground(.09, .95).rub([(-.6, -.09, .23), (.6, -.09, .23)], .045, .9, .002)
    l.scratch((-.45, -.11, .16), (-.2, -.11, .19), .004, .001, (0, -1, 0)).knock((.31, -.11, .22), .03, .012).knock((-.02, -.11, .22), .022, .008)
    def press(seed):
        return lambda q: q+np.stack([0*q[:, 0], .006*noise(q, 3.5, seed), .006*noise(q, 4, seed+1)], 1)
    P = []
    for k, (x, w, t) in enumerate(((-.29, .58, 1.0), (.30, .595, .92))):
        P.append(rock((w, .20, .24), (x, 0, .115-.006*k), 500+k, l, yaw=(.8, -.6)[k], cuts=14, deep=(.88, .995), lump=.022, flat=((0, -1), (0, 1), (2, -1)), tone=t, grey=(.1, .3)[k], edge=.016, tool='peck', press=press(70+k), grid=.035))
    return sit(P)
