"""A field boulder, weathered, with lichen, sunk a little into the ground."""
import math, numpy as np
from fine import Life, noise
from stone import rock, sit
WOOD, FOOT, STONE, CAGE = 'wood_planks', .10, True, .045
PX = 4096
def parts():
    l = Life(204).ground(.14, .95).sun((-.25, -.35, .9), .55).runs(.45, .2, .6, 22)
    l.split((-.34, -.30, .50), (.10, -.34, .12), .004, .022, (0, -1, 0), mid=True).split((.05, -.05, .60), (.30, .22, .45), .003, .016, (0, 0, 1), mid=True)
    return sit([rock((.98, .80, .66), (0, 0, .27), 601, l, yaw=20, tilt=(3, -6), cuts=40, deep=(.76, .97), lump=.17, flat=((2, -1),), tone=1.05, grey=.2, edge=.05, grid=.04),
            rock((.30, .24, .17), (.46, -.22, .06), 602, l, yaw=-30, tilt=(8, 5), cuts=18, deep=(.76, .97), lump=.13, tone=.9, grey=.35, grid=.035)])
