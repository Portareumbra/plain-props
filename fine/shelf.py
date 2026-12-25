"""A standing shelf: two side boards, four shelves let into them, two back battens."""
import math, numpy as np
from fine import AGE, Rope, Life, nail, noise, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench
WOOD, FOOT = 'wood_planks', .05
X, Y, H, T = .92, .30, 1.42, .026
Z = (.13, .50, .87, 1.24)
def life():
    L = Life(22); R = L.R; U = (0, 0, 1)
    for j, z in enumerate(Z):
        for _ in range((5, 6, 4, 2)[j]): L.ring((R.uniform(-X/2+.10, X/2-.10), R.uniform(-.07, .06), z+.011), R.uniform(.035, .065), U, R.uniform(.35, .75))                     # 1
        L.add(WEAR, lambda w, n, z=z, x=(-.2, .1, .0, .3)[j]: .8*np.clip(1-np.abs(w[:, 1]+Y/2)/.012, 0, 1)*np.exp(-((w[:, 0]-x)/.22)**2)*(np.abs(w[:, 2]-z) < .016)*np.clip(.6+noise(w, 25, 3), 0, 1), .0012)                # 2
        L.drag((R.uniform(-.2, .2), -.02, z+.011), (.15, 1, 0), (.28, 0, 0), U, 18, .14, (.0005, .0009), (.0001, .0004), .2)                                             # 3
    L.spill([(.22, -.06, Z[1]+.011), (.24, -.15, Z[1]+.005), (.24, -.15, Z[1]-.012)], .026, .8).runs(Z[1]-.01, .10, .7, 60, DARK, lambda w, n: np.abs(w[:, 0]-.24) < .05)      # 4
    for a in (-1, 1): L.rub([(a*X/2, -Y/2, .95), (a*X/2, -Y/2, 1.25)], .030, .8)                                                                                       # 5
    L.add(GRIME, lambda w, n: .35*np.clip(w[:, 1]/Y+.35, 0, 1)*(n[:, 2] > .6)*np.clip(.6+noise(w, 12, 4), 0, 1), 0, .4); L.ground(.07, .8); return L
def parts():
    B = Bench(22, life()); u = B.u
    for a in (-1, 1):
        def form(p, a=a): q = p.copy(); h = p[:, 0]+H/2; q[:, 0] -= np.clip(h/.02, 0, 1)*0+np.where(h < .085, 1, 0)*0; q[:, 1] -= .10*np.clip((h-H+.10)/.10, 0, 1)**2*np.clip(p[:, 1]/Y+.5, 0, 1)*a; return q
        B.board((H, Y, T), (a*(X/2-T/2), 0, H/2), (0, 0, 1), (0, -a, 0), form=form, segs=22, cross=4, strip=(2, 7)[a > 0], tone=((.80, .16), (.70, .22))[a > 0], splits=[(-H/2, .05*a, -H/2+.22, .0019, .012), (H/2, -.03, H/2-.12, .0013, .008)])
    for j, z in enumerate(Z):
        def form(p, j=j): q = p.copy(); q[:, 2] -= .006*AGE['deep']*(1-(p[:, 0]/X*2)**2); return q          # 6: it sags under the jars
        B.board((X-2*T+.016, Y-.012, .022), (0, .004, z), (1, 0, 0), (0, 1, 0), form=form, segs=18, cross=3, back=.5, edge=.0032, dents=16)
        for a in (-1, 1):
            for y in (-.08, .07): B.peg((a*(X/2+.0006), y, z), (a, 0, 0), .0065)
    for z in (.30, 1.31): b = B.board((X-.004, .085, .018), (0, Y/2+.009, z), (1, 0, 0), (0, 0, -1)); [nail(b, e*(X/2-.016), y, 1, 9000+int(z*100)+i) for i, (e, y) in enumerate(((-1, .02), (-1, -.02), (1, .02), (1, -.02)))]
    return B.P
