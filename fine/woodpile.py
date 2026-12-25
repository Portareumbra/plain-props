"""A pile of cut logs between two stakes."""
import math, numpy as np
from fine import AGE, Part, Life, at, noise, stick, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
WOOD, FOOT, BARK, CAGE = 'wood_planks', .03, True, .014
def parts():
    R = np.random.default_rng(47); u = lambda a, b: float(R.uniform(a, b)); P = []; r, ln, n = .062, .36, 7; step = 2*r-.0022; rise = step*math.sqrt(3)/2
    L = Life(47); L.ground(.09, .9); L.sun((0, -.5, 1), .6); L.add(DARK, lambda p, q: .6*np.clip(1-p[:, 2]/.12+.4*noise(p, 18, 5), 0, 1))
    k = 0
    for row, count in enumerate((n, n-1, n-2, n-3)):
        for i in range(count):
            y = (i-(count-1)/2)*step; z = r*.985+row*rise; x0 = u(-.022, .022); le = ln+u(-.03, .03); s = Life(470+k); s.ground(.01, .4); s.add(BLEACH, lambda p, q, k=k: .5*np.clip(.3+noise(p, 9, k), 0, 1))
            f = at((1, 0, 0), (0, 1, 0), (0, 0, 1), (x0, y, z), 0, u(-6, 6), le)
            for e in (-1, 1):
                c = np.array([x0+e*le/2, y, z])
                for _ in range(int(R.integers(0, 3))): a = u(0, 6.3); s.split(c, c+(0, r*.9*math.cos(a), r*.9*math.sin(a)), u(.0006, .0015), .006, (e, 0, 0))
            a0 = u(0, 6)
            P.append(Part('cyl', (le, r), f, 4700+k, wood=WOOD, tone=(u(.9, 1.3), u(.05, .35)), life=s, bark=lambda th, t: np.ones(np.broadcast(th, t).shape), edge=.005, around=36, segs=5, rings=3, dents=8, rough=1.2,
                          shape=lambda th, t, a0=a0: 1-.012*np.sin(2*th+a0)**2))
            k += 1
    for j, e in enumerate((-1, 1)):
        y = e*((n-1)/2*step+r+.02); P.append(stick((u(-.01, .01), y, 0), (u(-.01, .01), y+e*.012, .52), .024, .021, 4790+j, .006, 3, wood=WOOD, tone=(.7, .35), tool='knife', life=L, form=lambda p: np.stack([p[:, 0], p[:, 1], np.maximum(p[:, 2], 0)], 1)))
    return P
