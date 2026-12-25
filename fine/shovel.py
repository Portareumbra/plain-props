"""A winnowing shovel carved of wood, broad and flat, lying."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CAGE = 'wood_planks', 0, .010
def parts():
    l = Life(117); l.rub([(-.62, 0, .03), (-.50, 0, .03)], .04, 1.0).rub([(-.15, 0, .03), (0, 0, .025)], .04, .9).add(WEAR, lambda w, n: np.clip((w[:, 0]-.62)/.06+.3*noise(w, 40, 2), 0, 1), .002).add(GRIME, lambda w, n: .5*np.clip((w[:, 0]-.25)/.3, 0, 1)*np.clip(noise(w, 25, 3)*1.6, 0, 1))
    l.drag((.52, 0, .03), (1, 0, 0), (0, .12, 0), (0, 0, 1), 46, .16, (.0006, .0012), (.0002, .0008), .10).split((.70, .045, .02), (.52, .030, .02), .0022, .014)
    half = lambda x: np.interp((x-.24)/.46, [0, .10, .30, .9, 1], [.025, .095, .135, .15, .135])
    l.add(RAW, lambda w, n: .10*np.clip(1-((2*((w[:, 0]/.052+.35*np.floor(w[:, 1]/.040)+.3*noise(w, 9, 5)) % 1)-1)**2)*1.6, 0, 1)*(w[:, 0] > .26), .0006)
    l.add(WEAR, lambda w, n: np.clip((np.abs(w[:, 1])-half(w[:, 0])+.016)/.010+.5*noise(w, 45, 8), 0, 1)*(w[:, 0] > .28), .0015)
    for _ in range(46): x = l.R.uniform(.26, .70); y = l.R.choice([-1, 1])*half(x); l.knock((x, y, .016), l.R.uniform(.005, .014), l.R.uniform(.002, .005))
    for _ in range(40): x = l.R.uniform(.28, .66); y = l.R.uniform(-.8, .8)*half(x); d = l.R.uniform(-.5, .5); h = l.R.uniform(.015, .05); l.scratch((x, y, .022), (x+h*math.cos(d), y+h*math.sin(d), .022), .0011, .0009, (0, 0, 1))
    B = Bench(117, l)
    b = B.iron([(.24, 0, .016), (.45, 0, .012), (.70, 0, .012)], (0, 1, 0), lambda t: np.interp(t, [0, .10, .30, .9, 1], [.050, .19, .27, .30, .27]), lambda t: np.interp(t, [0, .5, 1], [.028, .016, .007]), segs=50, cross=18, mat='side', tone=(.90, .15), edge=.003)
    f0 = b.warp
    def warp(p): q = f0(p); t = np.clip((q[:, 0]-.28)/.2, 0, 1); q[:, 2] += t*(np.abs(q[:, 1])/.15)**2.2*.045; return q
    b.warp = warp; B.pole((-.66, 0, .030), (.27, 0, .026), .0185, .0215, .003, 2, around=18, segs=32, tone=(.82, .12)); return B.P
