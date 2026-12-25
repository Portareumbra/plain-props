"""A ladder: two peeled poles, eight rungs set through them, a cord round a split."""
import math, numpy as np
from fine import AGE, Rope, Life, noise, stick, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
WOOD, FOOT = 'wood_planks', .08
H = 2.42
def parts():
    R = np.random.default_rng(31); u = lambda a, b: float(R.uniform(a, b)); L = Life(14); P = []; poles = []
    for i, a in enumerate((-1, 1)):
        s = stick((a*.235, 0, 0), (a*.185, u(-.01, .01), H+a*.018), .0275, .0215, 800+i, .016, 9, wood=WOOD, tone=((.80, .72)[i], .32), life=L, around=16, dents=30, tool='knife'); P.append(s); poles.append(s)
        mid = lambda z, s=s: s.warp(np.array([[z/H*s.size[0]-s.size[0]/2, 0, 0]]))[0]; s.mid = mid; L.rub([mid(z) for z in np.linspace(1.0, 1.75, 7)], .034, .9)                                  # 2
    L.sun((.1, -1, .25), .75); L.ground(.07, .9).add(WEAR, lambda w, n: np.clip(1-w[:, 2]/.016, 0, 1)*np.clip(.3+1.5*noise(w, 60, 7), 0, 1), .003)                                          # 5 7
    L.drag((-.185, .02, 2.28), (0, 0, 1), (.02, 0, 0), (0, 1, 0), 14, .16).drag((.185, .02, 2.28), (0, 0, 1), (.02, 0, 0), (0, 1, 0), 14, .16).add(WEAR, lambda w, n: .8*np.clip((w[:, 2]-2.15)/.1, 0, 1)*np.clip(n[:, 1], 0, 1)*np.clip(.4+1.3*noise(w, 25, 3), 0, 1), .0008)        # 6
    z = .27; k = 0
    while z < H-.10:
        a, b = poles[0].mid(z+u(-.006, .006)), poles[1].mid(z+u(-.006, .006)); d = (b-a)/np.linalg.norm(b-a); new = k == 4; o = u(.034, .044); deep = (.0050, .0062, .0055, .0035, 0, .002, .0015, .001)[k]          # 1 4
        deep *= AGE['deep']**.7
        def tread(p, deep=deep): q = p.copy(); q[:, 2] = np.minimum(p[:, 2], .0150-deep*np.exp(-(p[:, 0]/.11)**4)); return q
        P.append(stick(a-d*o, b+d*o, .0165 if new else .0148, .0160 if new else .0140, 820+k, .003, 1, wood=WOOD, tone=(1.32, .2) if new else (u(.62, .85), u(.2, .35)), tool='knife', life=L, form=tread, dents=10))
        if deep > .001: L.rub([a+d*.09+(0, 0, .012), b-d*.09+(0, 0, .012)], .014, min(1, deep*250), .0003)
        if k == 2:                                                                                                                                                                         # 3
            c = b; L.split(c+(-.002, -.027, .10), c+(.004, -.027, -.30), .0016, .008, (0, -1, 0), True)
            for e, h in ((1, .052), (-1, -.052)): r = Rope(turns(c+(0, 0, h), (.0284, 0, 0), (0, .0284, 0), 5, (0, 0, .0088), 1.0, 16), .0044, 850+e, .85); r.life = Life(3).add(GRIME, lambda w, n: .5*np.clip(.4+noise(w, 50, 2), 0, 1)); P.append(r)
        z += u(.283, .300); k += 1
    return P
