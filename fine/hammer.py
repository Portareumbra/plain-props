"""A smith's hammer, lying: forged head with a flat face and a narrow peen, ash handle, iron wedge."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, nail, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench
WOOD, FOOT = 'wood_planks', 0
Z = .017
def life():
    L = Life(31); R = L.R
    L.rub([(.17, 0, Z), (.31, 0, Z)], .030, 1.0).add(DARK, lambda w, n: .45*np.clip((w[:, 0]-.13)/.05, 0, 1)*np.clip(.6+noise(w, 30, 3), 0, 1))                                   # 1
    L.add(WEAR, lambda w, n: np.clip((-w[:, 1]-.052)/.006, 0, 1)*np.clip(.75+.5*noise(w, 120, 4), 0, 1)).add(WEAR, lambda w, n: .8*np.clip((w[:, 1]-.050)/.008, 0, 1)*np.clip(.5+noise(w, 120, 5), 0, 1))     # 2
    for _ in range(9): L.knock((R.uniform(-.014, .014), -.060, Z+R.uniform(-.014, .014)), R.uniform(.002, .005), R.uniform(.0004, .0012))
    for _ in range(12): L.knock((R.uniform(.022, .055), R.choice([-1, 1])*.012, Z+R.uniform(-.01, .01)), R.uniform(.003, .007), R.uniform(.0006, .002))                             # 3
    return L.add(GRIME, lambda w, n: .5*np.clip(1-(w[:, 0]-.017)/.03, 0, 1)*(w[:, 0] > .012)*np.clip(.6+noise(w, 50, 6), 0, 1))
def parts():
    B = Bench(31, life()); sq = lambda th, t: (1-.22*np.abs(np.sin(th))**2)*(1+.10*np.exp(-((t-.93)/.07)**2)-.10*np.exp(-((t-.30)/.16)**2))
    h = B.pole((-.022, 0, Z), (.325, 0, Z), .0135, .0150, .0015, 0, around=24, segs=24, tone=(.80, .04), edge=.004); s0 = h.shape; h.shape = lambda th, t: s0(th, t)*sq(th, t)
    w = lambda t: np.interp(t, [0, .10, .18, .36, .50, .64, .80, 1], [.031, .032, .027, .029, .034, .030, .031, .033]); k = lambda t: np.interp(t, [0, .10, .18, .36, .50, .64, .80, 1], [.031, .032, .027, .030, .033, .028, .017, .005])
    B.iron([(0, -.062, Z), (0, .062, Z)], (1, 0, 0), w, k, segs=40, edge=.0045, cross=6); B.iron([(-.0232, 0, Z-.009), (-.0232, 0, Z+.009)], (0, 1, 0), .003, .003, segs=2)
    for q in B.P[:1]: pass
    return B.P
