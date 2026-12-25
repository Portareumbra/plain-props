"""A torch: a bundle of split resinous sticks, its head wound with tarred cord."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CAGE = 'wood_planks', 0, .010
H = .58
def parts():
    l = Life(112); l.rub([(0, 0, .10), (0, 0, .22)], .05, 1.0).add(DARK, lambda w, n: np.clip((w[:, 2]-.38)/.05+.4*noise(w, 30, 2), 0, 1)).add(GRIME, lambda w, n: .6*np.clip((w[:, 2]-.30)/.1+noise(w, 20, 3), 0, 1))
    B = Bench(112, l); P = [B.pole((0, 0, 0), (0, 0, H), .0140, .0155, .002, 1, around=14, segs=24, tone=(.7, .1))]
    for i in range(7): a = 2*math.pi*i/7; r = .020; e = B.u(-.035, .02); P.append(B.pole((r*math.cos(a)*.95, r*math.sin(a)*.95, B.u(.015, .06)), (r*math.cos(a)*1.25, r*math.sin(a)*1.25, H+e), .0085, .0095, .002, 1, around=9, segs=14, tone=(B.u(.65, 1.0), .12)))
    z = .455; k = 0
    for j in range(13): r = .0345+.0022*math.sin(j*1.7); P.append(Rope(turns((0, 0, z), (r, 0, 0), (0, r, 0), 1, (0, 0, .0078), 1.0, 40), .0044, 1121+j, .45)); z += .0082
    for i, zz in enumerate((.085, .29)): P.append(Rope(turns((0, 0, zz), (.0310, 0, 0), (0, .0310, 0), 3, (0, 0, .0058), 1.0, 40), .0030, 1140+i, .8))
    return P
