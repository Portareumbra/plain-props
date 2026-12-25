"""A gangplank: two long boards held by nailed cleats, walked on for years."""
import math, numpy as np
from fine import AGE, Part, Life, at, nail, noise, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
WOOD, FOOT = 'wood_planks', .03
def parts():
    R = np.random.default_rng(37); u = lambda a, b: float(R.uniform(a, b)); P = []; X, w, t = 2.4, .215, .045; U = (0, 0, 1)
    L = Life(37); walk = lambda p: np.exp(-(p[:, 1]/.13)**4)*np.clip(p[:, 2]/t*2-1, 0, 1)
    L.add(POLISH, lambda p, n: .8*walk(p)*np.clip(.5+noise(p, (5, 18, 18), 2), 0, 1)); L.add(GRIME, lambda p, n: .7*np.clip(noise(p, (9, 14, 14), 3)*2, 0, 1)*walk(p))
    L.add(BLEACH, lambda p, n: .7*(1-walk(p))); L.ground(.04, .9); L.add(DARK, lambda p, n: .8*np.clip((np.abs(p[:, 0])-X/2+.35)/.3+.5*noise(p, 20, 4), 0, 1)*np.where(p[:, 0] > 0, 1, .25))
    for _ in range(9): c = u(-X/2+.2, X/2-.2); L.scratch((c, u(-.1, .1), t), (c+u(.05, .3), u(-.12, .12), t), u(.0008, .0016), u(.0003, .001), U, .005)
    for _ in range(28): L.knock((u(-X/2, X/2), R.choice([-1, 1])*(w+.003), u(.01, t)), u(.008, .022), u(.002, .006))
    for j, s in enumerate((-1, 1)):
        sag = lambda p: p-np.stack([p[:, 0]*0, p[:, 0]*0, .006*np.exp(-(p[:, 0]/.6)**2)*np.clip(p[:, 2]/t*2, 0, 1)*np.exp(-(p[:, 1]/(w*.6))**2)], 1)
        P.append(Part('box', (X+u(-.03, .03), w, t), at((1, 0, 0), (0, 1, 0), U, (u(-.015, .015), s*(w/2+.002), t/2), u(-.001, .001), u(-.2, .2), X), 3700+j, wood=WOOD, life=L, strip=2+j*3, tone=(u(.8, 1.0), u(.15, .3)), edge=.006, segs=40, cross=4, tool='adze', cracks=3, dents=30, splits=[(e*X/2, u(-.06, .06), e*(X/2-u(.15, .35)), .0018, .008) for e in (-1, 1)]))
    for i in range(7):
        x = -X/2+.22+i*(X-.44)/6+u(-.015, .015); b = Part('box', (w*2+.03, .042, .024), at((0, 1, 0), (-1, 0, 0), U, (x, u(-.008, .008), t+.0112), u(-.001, .001), u(-.3, .3), w*2), 3710+i, wood=WOOD, life=L, tone=(u(.65, 1.05) if i != 4 else 1.35, u(.05, .3)), edge=.004, segs=12, cracks=2, dents=12); P.append(b)
        for k, y in enumerate((-w*.75, -w*.25, w*.25, w*.75)): nail(b, y, u(-.004, .004), 1, 3750+i*4+k)
    return P
