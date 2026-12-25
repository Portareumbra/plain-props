"""A pouring jug: thrown, spout pulled out with a finger, one strap handle."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, nail, noise, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, soft
WOOD, FOOT, CLAY = 'wood_planks', .012, True
H, R = .245, .085
def life():
    L = Life(53); L.rub([(.135, 0, .13), (.138, 0, .19)], .026, 1.0).runs(H-.02, .15, .9, 60, DARK, lambda w, n: np.exp(-((np.abs(np.arctan2(w[:, 1], w[:, 0]))-math.pi)/.35)**2)).add(POLISH, lambda w, n: .7*np.clip((w[:, 2]-H+.02)/.02, 0, 1))          # 1 2
    L.add(DARK, lambda w, n: .6*np.clip(1-w[:, 2]/.05+.6*noise(w, 20, 3), 0, 1)*np.clip(.5+.5*np.cos(np.arctan2(w[:, 1], w[:, 0])+1.4), 0, 1)).add(WEAR, lambda w, n: np.clip(1-w[:, 2]/.004, 0, 1)); return L.add(GRIME, lambda w, n: .35*np.clip(noise(w, 16, 5)*1.5, 0, 1))          # 3
def parts():
    l = life(); B = Bench(53, l); O = soft([(.052, 0), (.055, .003), (.066, .030), (R, .085), (.080, .130), (.050, .175), (.043, .200), (.050, .226), (.058, .240), (.0585, H)], 3)
    def form(p):
        q = p.copy(); t = np.arctan2(p[:, 1], p[:, 0]); d = np.abs(np.abs(t)-math.pi); u = np.clip((p[:, 2]-.195)/.05, 0, 1)**1.5; k = np.exp(-(d/.42)**2)*u; q[:, 0] -= .030*k; q[:, 2] += .010*k; q[:, 1] *= 1-.20*u*np.exp(-((d-.6)/.5)**2); r = 1+.012*np.cos(2*t+1); q[:, 0] *= r; return q          # the spout looks to -X
    B.add(Lathe(O, .0052, .008, 531, (1.0, .72), l, form=form, segs=(26, 14), around=40, bands=((.118, .1235), (.108, .110)), chips=((1.2, 'rim', .008), (-.7, 'foot', .009), (-2.2, 'foot', .006)), pitch=.0085, ridges=.0007))
    C = soft([(.043, 0, .222), (.075, 0, .232), (.112, 0, .222), (.134, 0, .190), (.132, 0, .150), (.108, 0, .115), (.080, 0, .098)], 3); s = B.iron(C, (0, 1, 0), lambda t: .026-.006*np.sin(t*math.pi)+.010*np.clip(t*8-7, 0, 1), .0095, segs=26, mat='clay', edge=.0035, tone=(1.0, .72), cross=2); return B.P
