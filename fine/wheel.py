"""A cart wheel standing by itself: five rim pieces, ten spokes, a turned nave, an iron tyre."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, nail, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, wheel, tilt
WOOD, FOOT = 'wood_planks', 0
R0 = .49
def life():
    L = Life(41); d = lambda w: np.hypot(w[:, 0], w[:, 2]-R0)
    L.add(GRIME, lambda w, n: .9*np.clip((d(w)-R0+.10)/.07+.9*noise(w, 13, 5), 0, 1)*(d(w) < R0-.008), 0, .4)                                                                                 # 1
    L.add(POLISH, lambda w, n: .35*(d(w) > R0-.002)*np.clip(.55+noise(w, 9, 3), 0, 1)).add(WEAR, lambda w, n: .35*(d(w) > R0-.003)*np.clip(1-np.abs(w[:, 1])/.018, 0, 1)*np.clip(.6+noise(w, 30, 4), 0, 1))          # 2
    L.add(DARK, lambda w, n: .85*np.clip(1-(d(w)-.045)/.055+.4*noise(w, 18, 6), 0, 1)*(np.abs(w[:, 1]) > .05)); return L.sun((.2, -1, .4), .75, lambda w, n: np.clip((R0-.06-d(w))/.05, 0, 1))                      # 3 4
def parts(): B = Bench(41, life(), tone=(.62, .88), grey=(.1, .3)); wheel(B, (0, 0, R0), R0); return B.P
