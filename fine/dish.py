"""A shallow pouring dish without foot or handle, with a round boss in the middle for the fingers."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CLAY, CAGE = 'wood_planks', 0, True, .005
def parts():
    l = Life(111); l.ring((0, 0, .008), .055, (0, 0, 1.), .8).spill([(.02, .01, .008), (.075, .045, .022), (.10, .063, .036)], .010, .75).rub([(0, -.112, .030), (.02, -.110, .030)], .03, .9).add(GRIME, lambda w, n: .45*np.clip(1-w[:, 2]/.012+.5*noise(w, 30, 2), 0, 1))
    O = soft([(.052, 0), (.075, .004), (.100, .016), (.112, .030), (.114, .038)], 3)
    P = [Lathe(O, .0055, .0080, 1111, (.85, .0), l, segs=(22, 18), around=56, ridges=.0003, pitch=.007, bands=((.022, .027),), chips=((1.9, 'rim', .008), (-.7, 'rim', .005)))]
    P.append(Lathe(soft([(.0245, .0072), (.023, .012), (.016, .018), (.006, .021)], 3), .004, .0085, 1112, (.85, .0), l, segs=(12, 3), around=36, ridges=.0001)); return P
