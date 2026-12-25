"""A bundle of peeled poles for scaffolding, lashed twice."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
WOOD, FOOT = 'wood_planks', .03
def parts():
    R = np.random.default_rng(43); u = lambda a, b: float(R.uniform(a, b)); P = []; X, r = 2.1, .034; c = 3*r
    L = Life(43); L.ground(.05, .9); L.sun((0, -.3, 1), .8); L.add(GRIME, lambda p, n: .6*np.clip((np.abs(p[:, 0])-X/2+.2)/.15+.6*noise(p, 25, 2), 0, 1))
    L.add(POLISH, lambda p, n: .5*np.clip(noise(p, (3, 18, 18), 5)*2, 0, 1)); L.add(DARK, lambda p, n: .7*np.clip(noise(p, (7, 40, 40), 6)*3-1.4, 0, 1))
    for _ in range(60): a = u(0, 6.3); L.knock((u(-X/2, X/2), c*math.cos(a), c+c*math.sin(a)), u(.006, .018), u(.0015, .004))
    at6 = [(0, 0)]+[(2*r*math.cos(i*math.pi/3), 2*r*math.sin(i*math.pi/3)) for i in range(6)]
    for i, (y, z) in enumerate(at6):
        ln = X+u(-.18, .14); x0 = u(-.06, .06); a0 = u(0, 6)
        P.append(Part('cyl', (ln, r+.0006), at((1, 0, 0), (0, 1, 0), (0, 0, 1), (x0, y, c+.019+z), 0, u(-20, 20), ln), 4300+i, wood=WOOD, life=L, tone=(u(.75, 1.2), u(.1, .4)), edge=.01, around=24, segs=24, rings=2, dents=18, tool='knife',
                      shape=lambda th, t, a0=a0: 1-.006*np.sin(3*th+a0+4*t)**2))
        for e in (-1, 1):
            v = np.array([x0+e*ln/2, y, c+.019+z]); a = u(0, 6.3); o = np.array([0, r*math.cos(a), r*math.sin(a)])
            if u(0, 1) < .55: L.split(v+o*u(.6, 1.0), v+o+(-e*u(.05, .18), 0, 0), u(.0009, .0020), .006, o/r)
    q = c+.0086
    for j, x in enumerate((-X*.31, X*.29)):
        line = [np.array((x+.019*f/(2*math.pi), q*math.cos(f), c+.019+q*math.sin(f))) for f in np.linspace(0, 8*math.pi, 200)]
        P.append(Rope(line, .0092, 4320+j, .95)); P[-1].life = Life(44+j).ground(.05)
    return P
