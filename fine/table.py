"""A kitchen table: three thick planks, four square legs, aprons and a stretcher, all pegged."""
import math, numpy as np
from fine import AGE, Rope, Life, nail, noise, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench
WOOD, FOOT = 'wood_planks', .05
X, Y, H, T = 1.46, .70, .735, .036
def life():
    L = Life(21); R = L.R; U = (0, 0, 1); top = lambda w, n: (w[:, 2] > H-.02)*np.clip(n[:, 2]*2, 0, 1)
    L.add(POLISH, lambda w, n: .8*np.clip(1-np.abs(w[:, 1]+Y/2)/.13, 0, 1)*np.clip(.7+noise(w, 5, 2), 0, 1)*(w[:, 2] > H-.05), .0004).add(POLISH, lambda w, n: .35*np.clip(.4+noise(w, 4, 5), 0, 1)*top(w, n))            # 1
    L.drag((.33, -.05, H), (.5, 1, 0), (.12, 0, 0), U, 55, .20, (.0005, .0010), (.0003, .0011), .30); L.add(RAW, lambda w, n: .40*np.exp(-(((w[:, 0]-.33)/.17)**2+((w[:, 1]+.05)/.12)**2)**2)*np.clip(.6+noise(w, 60, 4), 0, 1)*top(w, n), .0012)          # 2
    for x, y, r in ((-.38, .04, .058), (-.31, -.03, .050), (-.52, .17, .041), (.05, .20, .062)): L.ring((x, y, H), r, U, .65)          # 3
    L.spill([(-.18, .03, H), (-.10, -.09, H), (-.08, -.21, H)], .030, .55)          # 4
    for _ in range(26): L.knock((R.uniform(-X/2, X/2), R.choice([-1, 1], p=[.7, .3])*Y/2, H-R.uniform(.001, .03)), R.uniform(.005, .013), R.uniform(.001, .003))
    L.rub([(-.55, -Y/2+.09, .165), (.55, -Y/2+.09, .165)], .03, .5); L.ground(.05, .75).add(WEAR, lambda w, n: np.clip(1-w[:, 2]/.014, 0, 1)*np.clip(.3+1.5*noise(w, 60, 7), 0, 1), .003); return L
def parts():
    B = Bench(21, life()); u = B.u; W = [.238, .216, .240]; y = -Y/2; hz = H-T; ax, ay = X/2-.115, Y/2-.085
    for i, w in enumerate(W):
        m = y+w/2; y += w+.003; e = X/2+u(-.006, .006)
        def form(p, i=i, w=w):
            q = p.copy(); x = np.stack([p[:, 0], p[:, 0]*0, p[:, 0]*0], 1); q[:, 2] -= .004*AGE['deep']*np.exp(-((p[:, 0]-.33)/.17)**2)*np.clip(p[:, 2]/T*2, 0, 1)*(i < 2)
            if i == 0: q[:, 1] += np.clip(-p[:, 1]/w*2, 0, 1)*(.004*noise(x, 5, 3)+.0035*np.exp(-((p[:, 0]+.1)/.3)**2)*AGE['deep'])
            q[:, 0] += .003*noise(p*[0, 1, .3], 20, i)*np.clip(np.abs(p[:, 0])/X*8-3, 0, 1); return q
        B.board((2*e, w, T), (0, m, H-T/2), (1, 0, 0), (0, 1, 0), form=form, segs=26, cross=5, edge=.0045, back=.4, dents=20, strip=(3, 6, 1)[i], tone=((.74, .10), (.86, .06), (.66, .14))[i], splits=[(e, u(-.05, .05), e-u(.15, .32), .0018, .012), (-e, u(-.06, .06), -e+u(.08, .2), .0014, .009)])
    for a in (-1, 1):
        for b in (-1, 1): B.board((hz, .064, .064), (a*ax, b*ay, hz/2), (0, 0, 1), (1, 0, 0), segs=10, back=1, edge=.005, tone=(u(.6, .85), .12), splits=[(-hz/2, .008, -hz/2+.13, .0016, .008)])
        B.board((2*ay-.050, .105, .024), (a*(ax+.004), 0, hz-.054), (0, 1, 0), (0, 0, 1)); B.board((2*ay-.045, .05, .032), (a*ax, 0, .165), (0, 1, 0), (0, 0, 1), segs=6)
        for b in (-1, 1):
            B.peg((a*(ax+.006), b*ay, H+.0006), (0, 0, 1), .0095)
            for z in (hz-.035, hz-.078): B.peg((a*ax+.004, b*(ay+.0335), z), (0, b, 0), .0062)
    for b in (-1, 1): B.board((2*ax-.050, .105, .024), (0, b*(ay+.004), hz-.054), (1, 0, 0), (0, 0, 1))
    B.board((2*ax-.02, .058, .030), (0, 0, .165), (1, 0, 0), (0, 1, 0)); return B.P
