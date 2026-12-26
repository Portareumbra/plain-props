"""A piece of dry wall: field stones in courses without mortar, flat cap stones on top."""
import math, numpy as np
from fine import Life, noise
from stone import rock, sit
WOOD, FOOT, STONE, CAGE = 'wood_planks', .09, True, .014
L, D = 1.2, .36
PX = 4096
def parts():
    R = np.random.default_rng(21); u = lambda a, b: float(R.uniform(a, b)); l = Life(201).ground(.14, .9).runs(.55, .12, .5, 30).sun((-.3, -.4, .85), .45); P = []; z = 0.0; k = 300
    for i, hc in enumerate((.19, .16, .13, .085)):
        cap = i == 3; widths = []
        while sum(widths) < L: widths.append(u(.17, .24) if cap else u(.19, .40) if i == 0 else u(.14, .34))
        widths = np.array(widths)*L/sum(widths); x = -L/2
        for j, w in enumerate(widths):
            k += 1; ends = tuple((0, s) for s in ((-1,) if j == 0 else ())+((1,) if j == len(widths)-1 else ()))
            zz = z+hc/2+u(-.008, .008); d = D*(1.06 if cap else 1-.045*i)
            P.append(rock((w+(.004 if cap else .016), d+u(-.03, .03), hc+.022), (x+w/2, u(-.012, .012), zz), k, l, yaw=u(-3, 3) if not ends else 0, tilt=(u(-2, 2), u(-4, 4) if not ends else 0), cuts=9, deep=(.76, .98), lump=.085, flat=ends+(((2, -1),) if i == 0 else ()), tone=u(.86, 1.18), grey=u(0, .45), edge=u(.007, .015)))
            x += w
        z += hc-.004
    for j in range(5): P.append(rock((L/5.2, D*.5, .36), (-L/2+L/10+j*(L-L/5)/4, 0, .21), 390+j, l, cuts=4, lump=.05, tone=.55, grey=.3, grid=.08, fine=.35, back=.35))
    return sit(P)
