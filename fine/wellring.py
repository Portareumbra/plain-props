"""The ring of a well: nine curved blocks, a wide rim, grooves where ropes have run for years."""
import math, numpy as np
from fine import Life, noise
from stone import rock, sit
WOOD, FOOT, STONE, CAGE = 'wood_planks', .10, True, .012
R0, N = .52, 9
def parts():
    R = np.random.default_rng(91); u = lambda a, b: float(R.uniform(a, b)); P = []
    l = Life(207).ground(.14, .9).sun((-.3, -.4, .85), .4).runs(.40, .22, .7, 28)
    for a in (-1.9, -1.45, -.9, 1.3):          # rope grooves over the inner and outer edge
        c, s = math.cos(a), math.sin(a); l.rub([((R0-.10)*c, (R0-.10)*s, .41), ((R0-.04)*c, (R0-.04)*s, .475), ((R0+.07)*c, (R0+.07)*s, .475)], .011, 1.0, .012 if a < 0 else .007)
    l.rub([(-.2, -R0, .47), (.2, -R0, .47)], .09, .8)
    def arc(a0, z, r):
        return lambda p: np.stack([(r+p[:, 1])*np.cos(a0+p[:, 0]/r), (r+p[:, 1])*np.sin(a0+p[:, 0]/r), z+p[:, 2]], 1)
    for i in range(N):
        a = 2*math.pi*i/N+u(-.03, .03); w = 2*math.pi*R0/N
        P.append(rock((w+.006, .17+u(-.012, .012), .36), None, 900+i, l, warp=arc(a, .175+u(-.006, .006), R0), cuts=10, deep=(.86, .99), lump=.045, flat=((2, -1),), tone=u(.85, 1.12), grey=u(.05, .4), edge=.022, tool='peck'))
    for i in range(6):
        a = 2*math.pi*(i+.4)/6; w = 2*math.pi*R0/6
        P.append(rock((w+.004, .235, .10), None, 950+i, l, warp=arc(a, .405+u(-.004, .004), R0), cuts=9, deep=(.90, .995), lump=.018, tone=u(.95, 1.18), grey=u(0, .25), edge=.018, tool='peck'))
    return sit(P)
