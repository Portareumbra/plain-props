"""A cooking pot with a round belly, two loop handles and a lid with a knob."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CLAY = 'wood_planks', .04, True
def parts():
    l = Life(130); l.add(DARK, lambda w, n: np.clip((.11+.06*noise(w, 7, 2)-w[:, 2])/.05+.6*(w[:, 0] > .05)*np.clip(1-w[:, 2]/.2, 0, 1), 0, 1)).spill([(.11, -.02, .20), (.135, -.02, .14), (.12, -.01, .08)], .013, .7).rub([(-.02, -.03, .272), (.02, .03, .272)], .025, 1.0)
    for a in (-1, 1): l.rub([(0, a*.165, .155), (0, a*.165, .19)], .03, 1.0)
    O = soft([(.070, 0), (.092, .010), (.128, .055), (.140, .11), (.122, .165), (.098, .188), (.096, .200), (.110, .208), (.110, .214)], 3)
    P = [Lathe(O, .008, .014, 1301, (.62, .15), l, segs=(26, 10), around=48, chips=((2.0, 'rim', .010), (-.4, 'foot', .012)), ridges=.0006)]
    for a in (-1, 1): handle(P, [(0, a*.098, .192), (0, a*.150, .192), (0, a*.166, .165), (0, a*.148, .128), (0, a*.128, .120)], .0095, 1302+a, l, side=(1, 0, 0), wide=1.5, thick=.8, tone=(.62, .15))
    P.append(Lathe(soft([(.114, .212), (.116, .220), (.092, .236), (.050, .250), (.030, .257), (.028, .267), (.032, .276), (.022, .283), (.012, .286)], 3), .006, .218, 1305, (.68, .18), l, segs=(24, 4), around=48, ridges=.0005, chips=((.9, 'foot', .010),)))
    P.append(Part('cyl', (.012, .0140), at((0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 0, .2815)), 1307, mat='clay', life=l, edge=.004, around=24, tone=(.68, .18), cracks=0))
    return P
