"""An eating bowl on a low foot, with a repaired crack."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, nail, noise, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, soft
WOOD, FOOT, CLAY = 'wood_planks', 0, True
H, R = .082, .118
def life():
    L = Life(54); r = lambda w: np.hypot(w[:, 0], w[:, 1]); inn = lambda w, n: n[:, 0]*w[:, 0]+n[:, 1]*w[:, 1] < .001
    L.add(DARK, lambda w, n: .6*inn(w, n)*np.clip((.056-w[:, 2])/.006+.5*noise(w, 25, 3), 0, 1)*(n[:, 2] > .1)).add(POLISH, lambda w, n: .9*np.clip((w[:, 2]-H+.012)/.010, 0, 1)).add(WEAR, lambda w, n: np.clip(1-w[:, 2]/.003, 0, 1))          # 1 2
    for i in range(34): a = L.R.uniform(0, 6.3); q = L.R.uniform(0, .05); d = L.R.uniform(0, 6.3); h = L.R.uniform(.008, .03); m = np.array([q*math.cos(a), q*math.sin(a), .017]); e = np.array([math.cos(d), math.sin(d), 0])*h; L.scratch(m-e, m+e, .0006, .0002, (0, 0, 1), L.R.normal(0, .004), RAW, .6)          # 3
    return L.split((R*.96, .012, H+.002), (R*.55, .030, .022), .0009, .0022, (.8, 0, -.6)).add(GRIME, lambda w, n: .3*np.clip(noise(w, 18, 5)*1.5, 0, 1)*~inn(w, n))
def parts():
    l = life(); B = Bench(54, l); O = soft([(.046, 0), (.0465, .008), (.044, .013), (.060, .018), (.092, .034), (.111, .056), (.1165, .074), (R, H)], 3)
    def form(p): q = p.copy(); t = np.arctan2(p[:, 1], p[:, 0]); q[:, :2] *= (1+.013*np.cos(2*t)*p[:, 2]/H)[:, None]; q[:, 2] += .0018*np.cos(t+2)*(p[:, 2]/H)**2; return q
    B.add(Lathe(O, .0050, .015, 541, (1.0, .30), l, form=form, segs=(18, 14), around=48, back=1.0, bands=((.0755, .0815),), chips=((-1.3, 'rim', .008), (2.1, 'rim', .005), (.2, 'foot', .005)), pitch=.0075, ridges=.0006)); return B.P
