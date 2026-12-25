"""A distaff: a turned stick with its bundle of carded flax tied on."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CAGE = 'wood_planks', 0, .012
rad = lambda z: np.interp(z, [.20, .215, .245, .29, .33, .365, .385], [.012, .028, .044, .046, .038, .022, .011])
def parts():
    l = Life(105); l.rub([(0, 0, .03), (0, 0, .14)], .04, 1.0).add(GRIME, lambda w, n: .45*np.clip(noise(w, 40, 2)*1.5, 0, 1)*(w[:, 2] < .2))
    B = Bench(105, l); R = np.random.default_rng(105)
    S = Lathe([(float(rad(z)), float(z)) for z in (.20, .21, .23, .26, .29, .32, .35, .37, .385)], .008, .215, 1051, (1.05, .08), l, 'straw', segs=(20, 6), around=36); A = []
    for i in range(330):
        a = R.uniform(0, 6.283); q = R.uniform(.82, 1.06); z = np.linspace(.20+R.uniform(0, .012), .385+R.uniform(-.006, .012), 22); b = R.normal(0, .5); aa = a+b*(z-.29)*5+.15*np.sin(z*60+i); rr = rad(z)*q; A.append((np.stack([rr*np.cos(aa), rr*np.sin(aa), z], 1), R.uniform(.0010, .0019)))
    S.over = [Strands(A, 1052, (1.05, .08), l, around=6)]; P = [S, B.pole((0, 0, 0), (0, 0, .415), .0105, .0080, .001, 0, around=20, segs=30, tone=(.85, .1))]
    for i, (z, n) in enumerate(((.25, 1), (.33, 1))): r = float(rad(z))+.0016; P.append(Rope(turns((0, 0, z), (r, 0, 0), (0, r, 0), 2, (0, 0, .006), 1.0, 30), .0020, 1053+i, .65))
    for z in (0, .405): P.append(up(.0135 if z == 0 else .012, .018, z, 1056+int(z*10), l, edge=.005, around=20, segs=3, tone=(.7, .1), cracks=0))
    return P
