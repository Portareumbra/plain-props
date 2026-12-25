"""A stack of sawn boards drying on sticks."""
import math, numpy as np
from fine import AGE, Part, Life, at, noise, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
WOOD, FOOT = 'wood_planks', .03
def parts():
    R = np.random.default_rng(31); u = lambda a, b: float(R.uniform(a, b)); P = []; X, w, t, st = 1.5, .165, .032, .028; H = .05+4*(t+st)
    L = Life(31); U = (0, 0, 1)
    L.sun((0, -.2, 1), .9, lambda p, n: np.clip((p[:, 2]-H+.06)/.02, 0, 1)); L.ground(.10, .9)
    L.add(GRIME, lambda p, n: .55*np.clip((np.abs(p[:, 0])-X/2+.12)/.10+.6*noise(p, 25, 2), 0, 1)); L.add(DARK, lambda p, n: .5*np.clip(noise(p, (3, 25, 60), 3)*2-.5, 0, 1)*np.clip(1-p[:, 2]/.2, 0, 1))
    L.drag((.2, -.05, H), (1, .15, 0), (0, .08, 0), U, 14, .3, (.0007, .0012), (.0002, .0006), .1)
    z = .0
    def add(size, c, x, y, k, **a):
        P.append(Part('box', size, at(x, y, U, c, u(-.001, .001), u(-.25, .25), size[0]), k, wood=WOOD, life=L, edge=.0025, segs=int(size[0]/.05)+2, **a))
    for i, x in enumerate((-X*.37, 0, X*.37)): add((w*3+.04, .045, .05), (x, 0, .025), (0, 1, 0), (-1, 0, 0), 3100+i, tone=(.62, .35), cracks=2, dents=8)
    z = .05
    for row in range(4):
        y = -(w+.006)
        for j in range(3):
            if row == 3 and j == 2: break
            add((X+u(-.14, .08), w-u(0, .012), t), (u(-.05, .05), y+(w+.006)*j, z+t/2-.0004), (1, 0, 0), (0, 1, 0), 3110+row*3+j, tone=(u(.8, 1.15), u(.02, .25)), tool='adze', cracks=int(R.integers(0, 3)), dents=10)
        z += t
        if row < 3:
            for i, x in enumerate((-X*.37, 0, X*.37)): add((w*3+.03, .03, st), (x+u(-.01, .01), 0, z+st/2-.0008), (0, 1, 0), (-1, 0, 0), 3140+row*3+i, tone=(u(.55, .75), .3), cracks=1, dents=4)
            z += st-.0012
    return P
