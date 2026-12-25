"""A wheelbarrow of planks: one small wheel, two long handles, two legs, sloping sides."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, nail, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, wheel, tilt
WOOD, FOOT = 'wood_planks', .06
R0, XW = .19, .66
hz = lambda x: .205+(XW-x)*.150          # height and half distance of the handles
hy = lambda x: .085+(XW-x)*.150
def life():
    L = Life(43); d = lambda w: np.hypot(w[:, 0]-XW, w[:, 2]-R0)
    for a in (-1, 1): L.rub([(-.88, a*hy(-.88), hz(-.88)), (-.70, a*hy(-.70), hz(-.70))], .045, 1.0, .0006)                                                               # 1
    L.add(GRIME, lambda w, n: .9*np.clip((d(w)-R0+.07)/.05+.9*noise(w, 16, 5), 0, 1)*(np.abs(w[:, 1]) < .06)*(d(w) < R0-.008), 0, .4)                                          # 2
    L.add(GRIME, lambda w, n: .85*np.clip(noise(w, 8, 8)*1.7+.35, 0, 1)*(w[:, 0] < .45)*(w[:, 0] > -.38)*(n[:, 2] > .3), 0, .4).drag((0, 0, .33), (1, 0, 0), (0, .16, 0), (0, 0, 1), 36, .30, (.001, .0018), (.0003, .001), .3)      # 3
    L.ground(.09, .9).add(WEAR, lambda w, n: np.clip(1-w[:, 2]/.014, 0, 1)*np.clip(.3+1.5*noise(w, 50, 7), 0, 1), .003); return L.sun((0, -.3, 1), .7)
def parts():
    l = life(); B = Bench(43, l, tone=(.64, .92), grey=(.1, .3)); u = B.u; P = lambda x, a, dz=0: np.array([x, a*hy(x), hz(x)+dz])
    wheel(B, (XW, 0, R0), R0, n=6, m=3, hub=(.043, .125), fell=(.050, .040), spoke=.0125, tyre=.036, new=-1); B.pole((XW, -.115, R0), (XW, .115, R0), .0150, .0145, 0, 0, around=10, segs=3)
    for a in (-1, 1):
        p, q = P(XW+.055, a), P(-.90, a); L = np.linalg.norm(q-p); d = (p-q)/L; s = np.cross((0, 0, 1.), d); s /= np.linalg.norm(s)
        def form(p, L=L): q = p.copy(); t = p[:, 0]/L+.5; k = 1-.42*np.clip((.17-t)/.05, 0, 1); q[:, 1:] *= k[:, None]; return q          # handles shaved round
        B.board((L, .042, .046), (p+q)/2, d, s, form=form, segs=30, cross=2, edge=.007, strip=(2, 6)[a > 0], dents=20)
        B.board((.036, .040, .030), P(XW, a, -.034), (1, 0, 0), (0, 1, 0), segs=2, cracks=0)
        x = -.22; g = P(x, a); B.board((g[2]+.075, .046, .034), (x, a*(hy(x)+.038), (g[2]+.075)/2), (0, 0, 1), (1, 0, 0), segs=8, edge=.005, splits=[(-(g[2]+.075)/2, .005, -.08, .0016, .009)]); B.peg((x, a*(hy(x)+.0555), g[2]), (0, a, 0), .009)
    x = -.22; B.board((2*hy(x)+.05, .036, .024), (x, 0, .135), (0, 1, 0), (0, 0, 1), segs=6)
    sl = np.array([-1, 0, .150]); sl /= np.linalg.norm(sl); X = np.linspace(.36, -.27, 5)
    for i, x in enumerate(X): b = B.board((2*hy(x)+.046, .150, .020), (x, 0, hz(x)+.0335), (0, 1, 0), sl, segs=6, cross=2, strip=(3, 1, 6, 2, 7)[i]); [nail(b, a*hy(x), e*.04, -1, 4300+i*9+e+a*3, .006) for a in (-1, 1) for e in (-1, 1)]; [nail(b, a*hy(x), e*.04, 1, 4390+i*9+e+a*3, .006) for a in (-1, 1) for e in (-1, 1)]
    for a in (-1, 1):
        for j in (0, 1):
            h = .055+j*.118; p, q = P(.43, a), P(-.345, a); o = lambda c: c+np.array([0, a*(.010+.42*h), h+.040]); p, q = o(p), o(q); L = np.linalg.norm(p-q); d = (p-q)/L; v = np.array([0, a*.42, 1.]); v -= d*(v@d); v /= np.linalg.norm(v); b = B.board((L, .114, .018), (p+q)/2, d, v, segs=12, cross=2, strip=(5, 8, 4, 1)[j*2+(a > 0)], splits=[(L/2, u(-.03, .03), L/2-u(.1, .2), .0016, .010)])
        for x in (.36, -.27): p = P(x, a, -.01); B.board((.265, .034, .026), p+np.array([0, a*(.0180+.42*.115), .135]), (0, a*.42, 1), (1, 0, 0), segs=5)
    for j in (0, 1): h = .055+j*.118; B.board((2*(hy(.43)+.42*h)+.012, .114, .018), (.436, 0, hz(.43)+h+.034), (0, 1, 0), (.05, 0, 1), segs=6, cross=2)
    return B.P
