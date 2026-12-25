"""A hoe as it lies on the ground: long handle, broad blade worn round."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, nail, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench
WOOD, FOOT = 'wood_planks', 0
def life():
    L = Life(33)
    L.rub([(.55, 0, .11), (.80, 0, .085)], .040, .9).rub([(1.0, 0, .06), (1.28, 0, .03)], .040, 1.0)                                                                          # 1
    L.add(WEAR, lambda w, n: np.clip((.050-w[:, 2])/.02, 0, 1)*(w[:, 0] < .13)*np.clip(.55+.8*noise(w*[1, 1, .2], 70, 4), 0, 1))                                                 # 2
    L.add(GRIME, lambda w, n: .95*np.clip(noise(w, 22, 5)*1.8+.25, 0, 1)*(w[:, 0] < .16)*(w[:, 2] > .035), .0) .add(GRIME, lambda w, n: .6*np.clip(1-(w[:, 0]-.02)/.25, 0, 1)*(w[:, 2] > .10)*np.clip(.5+noise(w, 20, 6), 0, 1))           # 3
    return L.sun((0, 0, 1), .5)
def parts():
    B = Bench(33, life()); a, b = np.array([-.045, 0, .172]), np.array([1.36, 0, .0165]); d = (b-a)/np.linalg.norm(b-a); B.pole(a, b, .0155, .0165, .006, 3, around=14, segs=22, tone=(.78, .22)); m = B.P[-1]; q = m.warp; ax = lambda s: a+d*s
    k = Part('cyl', (.052, .0205), at(d, (0, 1, 0), np.cross(d, (0, 1, 0)), ax(.046)), 3390, mat='iron', edge=.002, around=18, segs=3, life=B.life, shape=lambda th, t: 1+.02*np.cos(3*th)-.06*t); B.add(k)
    w = lambda t: np.interp(t, [0, .10, .18, .25, .33, .45, .65, .85, 1], [.034, .036, .052, .080, .108, .132, .150, .157, .152]); h = lambda t: np.interp(t, [0, .2, 1], [.0085, .0058, .0016]); c = ax(.030)
    b1 = B.iron([c+(-.004, 0, -.010), c+(.018, 0, -.040), c+(.034, 0, -.090), c+(.040, 0, -c[2]+.0006)], (0, 1, 0), w, h, segs=22, cross=8, edge=.0008); f0 = b1.warp
    def warp(p): q = f0(p); lo = np.clip(1-q[:, 2]/.06, 0, 1); q[:, 2] += lo*(np.abs(q[:, 1]/.075)**3*.016+.0016*np.sin(q[:, 1]*95)*np.clip(np.abs(q[:, 1])*30, 0, 1)); return q          # worn round, with small nicks
    b1.warp = warp; settle(b1); return B.P
