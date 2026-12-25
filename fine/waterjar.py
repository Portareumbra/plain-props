"""A water jar with a narrow neck, two side handles and one at the back."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CLAY = 'wood_planks', .05, True
H = .44
def parts():
    l = Life(102); R = l.R
    l.runs(H-.02, .20, .7, 30, DARK, lambda w, n: (w[:, 0] > 0)*(n[:, 2] > -.6)).ground(.08, .9).add(BLEACH, lambda w, n: .8*np.exp(-((w[:, 2]-.10+.04*noise(w, 7, 3))/.03)**2)*np.clip(noise(w, 25, 4)*1.8+.35, 0, 1))
    for a in (-1, 1): l.rub([(0, a*.17, .265), (0, a*.17, .305)], .045, 1.0)
    l.rub([(-.12, 0, .34), (-.10, 0, .42)], .04, .9).add(DARK, lambda w, n: .5*np.clip((.30-w[:, 2])/.05+.6*noise(w, 8, 7), 0, 1)*(np.hypot(w[:, 0], w[:, 1]) < .14)*(w[:, 2] > .02))
    O = soft([(.070, 0), (.074, .012), (.105, .05), (.148, .14), (.162, .23), (.148, .30), (.100, .345), (.052, .375), (.046, .405), (.050, .42), (.072, .432), (.073, H)], 3)
    P = [Lathe(O, .009, .016, 1021, (.95, .08), l, segs=(30, 12), around=48, bands=((.285, .300), (.272, .277), (.120, .128)), chips=((.4, 'rim', .014), (2.3, 'foot', .016), (-1.2, 'foot', .012)))]
    for a in (-1, 1): handle(P, [(-.02*0, a*.150, .255), (0, a*.196, .270), (0, a*.200, .300), (0, a*.142, .306)], .0105, 1022+a, l, side=(1, 0, 0), wide=1.15)
    handle(P, [(-.058, 0, .412), (-.100, 0, .428), (-.135, 0, .385), (-.140, 0, .310), (-.118, 0, .296)], .0100, 1025, l, wide=1.6, thick=.8)
    return P
