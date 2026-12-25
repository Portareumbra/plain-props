"""A small oil lamp of clay with a long nozzle and a ring handle."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CLAY, CAGE = 'wood_planks', 0, True, .004
def parts():
    l = Life(115); l.add(DARK, lambda w, n: np.clip((w[:, 0]-.060)/.018+.5*noise(w, 60, 2), 0, 1)).spill([(.02, .0, .033), (.04, -.035, .020), (.02, -.045, .006)], .008, .8).rub([(-.075, 0, .020), (-.065, 0, .036)], .018, 1.0).add(GRIME, lambda w, n: .5*np.clip(1-w[:, 2]/.010, 0, 1))
    def form(p): q = p.copy(); a = np.arctan2(p[:, 1], p[:, 0]); r = np.hypot(p[:, 0], p[:, 1]); k = 1+.72*np.exp(-(a/.36)**2)*np.clip((r-.018)/.022, 0, 1); q[:, :2] *= k[:, None]; return q
    O = soft([(.030, 0), (.040, .004), (.052, .016), (.049, .028), (.036, .034), (.018, .033), (.016, .037)], 3)
    P = [Lathe(O, .005, .007, 1151, (.85, .15), l, form=form, segs=(22, 6), around=64, ridges=.0002, pitch=.005, chips=((2.2, 'foot', .005),))]
    handle(P, [(-.046, 0, .030), (-.062, 0, .042), (-.076, 0, .030), (-.070, 0, .014), (-.048, 0, .012)], .0055, 1152, l, wide=1.5)
    P.append(Lathe([(.0065, .026), (.0065, .031), (.0075, .033)], .0022, .027, 1153, (.35, .3), l, segs=(5, 3), around=24, ridges=0, at=(.070, 0, 0), form=lambda p: p+(.068, 0, 0)))
    return P
