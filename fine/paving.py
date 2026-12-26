"""A square of paving: flat slabs of broken outline, their tops worn by feet."""
import math, numpy as np
from fine import Life, noise
from stone import rock, sit
WOOD, FOOT, STONE, CAGE = 'wood_planks', 0, True, .010
def parts():
    R = np.random.default_rng(31); u = lambda a, b: float(R.uniform(a, b)); P = []; k = 400; y = -.6
    l = Life(202).rub([(-.5, -.15, .08), (.5, .12, .08)], .28, .8).add(5, lambda w, n: .8*np.clip((.052-w[:, 2])/.02, 0, 1), 0, .4).add(1, lambda w, n: .5*np.clip(noise(w, 6, 5)*2-.2, 0, 1)*(n[:, 2] > .7), 0, .4)
    for hr in (.44, .36, .40):
        ws = []
        while sum(ws) < 1.2: ws.append(u(.30, .56))
        ws = np.array(ws)*1.2/sum(ws); x = -.6
        for w in ws:
            k += 1; P.append(rock((w+.022, hr+.022, .075), (x+w/2, y+hr/2, .030+u(-.004, .006)+(k*5%9)*.0012), k, l, yaw=u(-1.6, 1.6), tilt=(u(-1.2, 1.2), u(-1.2, 1.2)), cuts=9, upright=True, deep=(.88, .995), lump=.035, level=.25, flat=((2, -1),), tone=u(.86, 1.16), grey=u(0, .4), edge=u(.010, .018), grid=.05)); x += w
        y += hr
    P.append(rock((1.17, 1.17, .03), (0, 0, .012), 499, l, cuts=4, lump=.01, tone=.42, grey=.5, grid=.08, fine=.3, back=.3))
    return sit(P)
