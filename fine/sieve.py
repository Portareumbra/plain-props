"""A grain sieve: a bent hoop of split wood over a lattice of rushes."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CAGE = 'wood_planks', 0, .006
R0 = .22
def parts():
    l = Life(129); l.rub([(-.06, -R0, .09), (.06, -R0, .09)], .05, 1.0).rub([(-.06, R0, .09), (.06, R0, .09)], .05, 1.0).add(GRIME, lambda w, n: .7*np.clip(noise(w, 14, 2)*1.6+.2, 0, 1)*(w[:, 2] < .025))
    B = Bench(129, l)
    B.hoop((0, 0, .047), (0, 0, 1), R0, .092, .008, segs=90, over=.11, start=.4, mat='side', tone=(.95, .1), splits=[(.62, .02, .45, .0012, .006)])
    B.hoop((0, 0, .088), (0, 0, 1), R0+.0085, .018, .006, segs=90, over=.07, start=2.6, mat='side', tone=(.75, .12))
    for i in range(20): a = 2*math.pi*i/20+.1; B.peg(((R0+.0145)*math.cos(a), (R0+.0145)*math.sin(a), .088), (math.cos(a), math.sin(a), 0), .0042, .014)
    d = Part('cyl', (.006, R0+.002), at((0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 0, .016)), 1291, mat='straw', life=l, tone=(.45, .3), around=72, segs=1, rings=10, cracks=0, dents=0, edge=.001, rough=0)      # no knocks on the thin disc: at its rim they folded it inside out
    A = []; R = np.random.default_rng(129)
    for axis in (0, 1):
        for k, c in enumerate(np.arange(-R0+.008, R0, .0125)):
            h = math.sqrt(max(R0**2-c**2, 1e-4)); t = np.linspace(-h, h, max(8, int(h/.003))); z = .0185+.0016*np.cos(t/.0125*math.pi+(k+axis)*math.pi)
            A.append((np.stack([t, t*0+c, z] if axis == 0 else [t*0+c, t, z], 1), .0022))
    d.over = [Strands(A, 1292, (.95, .25), l, flat=.6, around=7), Part('cyl', (.002, R0+.002), at((0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 0, .0140)), 1293, mat='straw', life=l, tone=(.18, .5), around=72, segs=1, rings=2, cracks=0, dents=0, edge=.0005)]
    B.add(d); return B.P
