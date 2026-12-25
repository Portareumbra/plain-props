"""A hay rake lying on its teeth: head with nine pegs, two braces, long handle."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, nail, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench
WOOD, FOOT = 'wood_planks', 0
ZH = .078
def life():
    L = Life(34); L.rub([(.75, 0, .05), (1.0, 0, .04)], .04, .9).rub([(1.25, 0, .03), (1.5, 0, .015)], .04, 1.0)                                          # 1
    L.add(WEAR, lambda w, n: .8*np.clip((.035-w[:, 2])/.025, 0, 1)*(w[:, 0] < .05)).add(DARK, lambda w, n: .5*np.clip((.02-w[:, 2])/.012, 0, 1)*(w[:, 0] < .05)); return L.sun((0, 0, 1), .85).ground(.02, .4)             # 2 3
def parts():
    B = Bench(34, life(), tone=(.68, .95), grey=(.15, .35)); u = B.u; W = .60; S = np.linspace(-W/2+.045, W/2-.045, 9); G = np.array([0, 0, ZH]); d = lambda z0, x: np.array([x, 0, z0])
    B.board((W, .040, .034), (0, 0, ZH), (0, 1, 0), (-1, 0, 0), segs=16, edge=.006, strip=4, dents=14, splits=[(W/2, .004, W/2-.09, .0016, .010)])
    for i, y in enumerate(S):
        L = .050 if i == 6 else .096          # 4: one tooth broke
        s = B.pole((u(-.003, .003), y, ZH+.0225), (u(-.012, .004), y+u(-.006, .006), ZH+.0225-L+.0), .0072, .0050, .001, 0, around=9, segs=5, edge=.002, dents=1, tone=(1.25, .05) if i == 2 else (u(.7, .95), .2)); 
        if i != 6: settle(s, u(0, .0012))
    e = np.array([1.62, 0, .0150]); a = np.array([-.030, 0, ZH+.002]); B.pole(a, e, .0150, .0140, .010, 5, around=14, segs=24, dents=18); h = B.P[-1]; settle(h); ax = lambda x: h.warp(np.array([[(x+.03)/1.65*h.size[0]-h.size[0]/2, 0, 0]]))[0]
    for b in (-1, 1): B.pole((-.012, b*.205, ZH), ax(.36)+(0, b*.006, .0), .0070, .0062, .004, 1, around=9, segs=9)
    r = Rope(turns(ax(.345), (0, .0215, 0), (0, 0, .0175), 6, (.0068, 0, 0), .85, 18), .0034, 8700, .9); r.life = Life(3).add(GRIME, lambda w, n: .5*np.clip(.4+noise(w, 50, 2), 0, 1)); B.add(r); return B.P
