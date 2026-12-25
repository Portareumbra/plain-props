"""Smith's tongs, lying: two forged bars crossed on a rivet."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, nail, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench
WOOD, FOOT = 'wood_planks', 0
Z = .0103
def life():
    L = Life(36); L.add(POLISH, lambda w, n: .3*np.clip((w[:, 0]-.22)/.10, 0, 1)*np.clip(.7+noise(w, 25, 3), 0, 1)).add(WEAR, lambda w, n: .08*np.clip((w[:, 0]-.24)/.12, 0, 1)*np.clip(noise(w, 50, 4)*2+.2, 0, 1))                       # 1
    L.add(RAW, lambda w, n: .35*np.clip((-w[:, 0]-.075)/.03, 0, 1)*np.clip(.5+noise(w, 80, 5), 0, 1)).add(GRIME, lambda w, n: .5*np.exp(-(np.hypot(w[:, 0], w[:, 1])/.022)**4)); return L                                              # 2 3
def parts():
    B = Bench(36, life())
    for a in (-1, 1):
        k = a*.0046; X = [(-.125, .004), (-.095, .0045), (-.070, .012), (-.045, .016), (-.020, .009), (0, 0), (.030, -.012), (.080, -.019), (.20, -.024), (.33, -.030), (.46, -.042)]; pts = [(x, a*y, Z+k*np.exp(-(x/.030)**4)) for x, y in X]
        w = lambda t: np.interp(t, [0, .06, .14, .20, .235, .30, .5, 1], [.013, .014, .012, .016, .023, .012, .0095, .0082]); h = lambda t: np.interp(t, [0, .06, .14, .20, .235, .30, .5, 1], [.0060, .0075, .0105, .0095, .0088, .0105, .0098, .0085])
        B.iron(pts, (0, 1, 0) if True else None, lambda t, w=w, h=h: w(t), h, segs=56, edge=.0024, cross=2)
    B.add(Part('cyl', (.0205, .0068), at((0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 0, Z)), 3690, mat='iron', edge=.003, around=14, segs=2, life=B.life, shape=lambda th, t: 1+.04*np.cos(3*th))); [settle(q) for q in ()]; return B.P
