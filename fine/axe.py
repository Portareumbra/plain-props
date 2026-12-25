"""A felling axe, lying: forged bearded head, ground edge, curved handle."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, nail, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench
WOOD, FOOT = 'wood_planks', 0
Z = .0165
def life():
    L = Life(32); R = L.R
    L.rub([(.42, .012, Z), (.60, .022, Z)], .035, 1.0).rub([(.16, 0, Z), (.26, 0, Z)], .035, .6).add(DARK, lambda w, n: .4*np.clip((w[:, 0]-.38)/.08, 0, 1)*np.clip(.6+noise(w, 30, 3), 0, 1))       # 1
    L.add(WEAR, lambda w, n: np.clip((-w[:, 1]-.118+.006*noise(w*[1, 0, 0], 30, 8))/.003, 0, 1)*np.clip(.85+.4*noise(w*[1, .1, 1], 160, 4), 0, 1), .0003)          # 2
    L.drag((-.005, -.075, Z+.008), (.15, 1, 0), (.03, 0, 0), (0, 0, 1), 26, .06, (.0004, .0008), (.0001, .0002), .3)
    L.add(WEAR, lambda w, n: .7*np.clip((w[:, 1]-.030)/.005, 0, 1)*np.clip(.4+noise(w, 90, 5), 0, 1))                                                                                                 # 3
    for _ in range(14): L.knock((R.uniform(.030, .085), R.uniform(-.018, -.010), Z+R.uniform(-.008, .008)), R.uniform(.003, .008), R.uniform(.0008, .0022))                                             # 4
    return L.add(GRIME, lambda w, n: .5*np.clip(1-(w[:, 0]-.024)/.05, 0, 1)*(w[:, 0] > .02)*np.clip(.6+noise(w, 50, 6), 0, 1))
def parts():
    B = Bench(32, life()); h = B.pole((-.030, 0, Z), (.63, .004, Z), .0150, .0155, 0, 0, around=16, segs=26, tone=(.84, .06), edge=.004); s0 = h.shape; w0 = h.warp
    h.shape = lambda th, t: s0(th, t)*(1-.25*np.abs(np.cos(th))**2*0-.20*np.abs(np.sin(th))**2)*(1+.16*np.exp(-((t-.965)/.045)**2)-.08*np.exp(-((t-.75)/.15)**2)); h.warp = lambda p: w0(p)+np.outer(.020*np.sin((np.clip(p[:, 0]/.66+.5, 0, 1)-.1)*5.2)*np.clip((p[:, 0]/.66+.5)*2-.2, 0, 1), (0, 1, 0))
    v = [0, .20, .40, .55, .75, .92, 1]; k = lambda t: np.interp(t, v, [.026, .032, .032, .021, .0125, .0055, .0009]); y0, y1 = .036, -.132; n = 30
    w = lambda t: np.interp(t, v, [.044, .046, .046, .050, .068, .098, .108]); b = B.iron([(0, y0, Z), (0, y1, Z)], (1, 0, 0), w, k, segs=n, edge=.0028, cross=6); f0 = b.warp
    def warp(p): q = f0(p); t = np.clip((y0-q[:, 1])/(y0-y1), 0, 1); q[:, 0] += .020*np.clip((t-.4)/.6, 0, 1)**1.4; q[:, 1] += 2.6*(q[:, 0]-.020)**2*np.clip((t-.5)*2, 0, 1); return q          # the beard, and the bow of the edge
    b.warp = warp; B.iron([(-.0312, -.012, Z), (-.0312, .012, Z)], (0, 0, 1), .004, .003, segs=2); return B.P
