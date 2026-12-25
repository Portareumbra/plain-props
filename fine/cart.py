"""A two-wheeled cart at rest: shafts on the ground, open rack sides, plank bed."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, nail, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, wheel, tilt
WOOD, FOOT = 'wood_planks', 0
R0, Y, X0, X1, ZB = .50, .80, -.72, .74, .628
C = np.array([0, 0, R0])
def life():
    L = Life(42); U = (0, 0, 1); d = lambda w: np.hypot(w[:, 0], w[:, 2]-R0); wh = lambda w: np.abs(w[:, 1]) > .46
    L.add(GRIME, lambda w, n: .9*np.clip((d(w)-R0+.10)/.07+.9*noise(w, 13, 5), 0, 1)*wh(w)*(d(w) < R0-.008), 0, .4).add(WEAR, lambda w, n: .7*(np.abs(d(w)-R0) < .003)*wh(w)*np.clip(.6+noise(w, 30, 4), 0, 1))                 # 1
    L.add(DARK, lambda w, n: .85*np.clip(1-(d(w)-.045)/.05+.4*noise(w, 18, 6), 0, 1)*wh(w))
    L.drag((0, 0, ZB), (1, .05, 0), (0, .35, 0), U, 70, .55, (.0010, .0018), (.0003, .0012), .12).add(WEAR, lambda w, n: .8*np.clip(1-np.abs(w[:, 0]-X0)/.03, 0, 1)*(np.abs(w[:, 2]-ZB) < .035)*np.clip(.5+noise(w, 20, 3), 0, 1), .003)      # 2
    for a in (-1, 1): L.rub([(1.70, a*.31, .56), (2.02, a*.30, .56)], .05, 1.0).rub([(-.25, a*Y/2, ZB+.33), (.35, a*Y/2, ZB+.33)], .05, .75)                                                                                                      # 3
    L.add(GRIME, lambda w, n: .6*np.clip(noise(w, 6, 8)*1.6+.2, 0, 1)*(n[:, 2] > .7)*(np.abs(w[:, 2]-ZB) < .03), 0, .4); return L.sun((.1, -.4, 1), .85)
def parts():
    l = life(); B = Bench(42, l, tone=(.62, .92), grey=(.12, .32)); u = B.u
    for a in (-1, 1): wheel(B, (0, a*.575, R0), R0, tyre=.046, new=3 if a < 0 else -1, turn=.2+a*.3); B.pole((0, a*.445, R0), (0, a*.745, R0), .036, .030, 0, 0, around=14, segs=4, tone=(.55, .1)); B.k += 1; B.board((.115, .016, .010), (0, a*.722, R0), (0, 0, 1), (1, 0, 0), segs=2, tone=(1.0, .1), cracks=0)
    k = len(B.P); B.board((.94, .085, .085), (0, 0, R0), (0, 1, 0), (0, 0, 1), segs=10, edge=.006)
    for a in (-1, 1):
        B.pole((X0-.05, a*.30, R0+.066), (2.06, a*.30, R0+.050), .031, .022, .016, 6, around=14, segs=30, dents=24)
        for x in (X0+.10, X1-.10): B.board((.050, .055, .040), (x, a*.30, ZB-.040), (1, 0, 0), (0, 1, 0), segs=2, cracks=0)
    for x in (X0+.10, X1-.10): B.board((Y+.04, .060, .030), (x, 0, ZB-.040), (0, 1, 0), (-1, 0, 0), segs=8)
    W = np.array([.158, .140, .168, .150, .152]); W *= (Y-.02)/W.sum(); y = -Y/2+.002
    for i, w in enumerate(W):
        m = y+w/2; y += w+.004; e = u(-.02, .02); b = B.board((X1-X0+e, w, .026), ((X0+X1)/2, m, ZB-.013), (1, 0, 0), (0, 1, 0), segs=18, cross=2, strip=(3, 1, 6, 2, 7)[i], dents=18, back=.6, splits=[(-(X1-X0+e)/2, u(-.04, .04), -.72+u(.2, .4), .0021, .014)])
        for x in (X0+.10, X1-.10): nail(b, x-(X0+X1)/2, u(-.03, .03), 1, 4200+i*7+int(x*10), .007)
    for a in (-1, 1):
        S = np.linspace(X0+.07, X1-.07, 5)
        for i, x in enumerate(S): B.pole((x, a*(Y/2-.022), ZB-.04), (x+u(-.01, .01), a*(Y/2+.035), ZB+.335), .0155, .0125, .003, 1, around=10, segs=6)
        B.pole((X0-.02, a*(Y/2+.034), ZB+.325), (X1+.03, a*(Y/2+.034), ZB+.325), .0215, .0190, .006, 4, around=12, segs=16); B.board((X1-X0, .085, .018), (0.01, a*(Y/2-.012+.019), ZB+.075), (1, 0, 0), (0, 0, 1), segs=14); B.board((X1-X0-.02, .070, .018), (0.01, a*(Y/2+.009+.013), ZB+.195), (1, 0, 0), (0, 0, 1), segs=14)
    b = B.board((Y-.01, .150, .022), (X1-.012, 0, ZB+.077), (0, 1, 0), (0, 0, 1), segs=8); B.board((Y-.01, .120, .022), (X1-.012, 0, ZB+.222), (0, 1, 0), (0, 0, 1), segs=8); [B.pole((X1-.035, a*.24, ZB-.01), (X1-.030, a*.24, ZB+.30), .014, .012, .001, 0, around=9, segs=4) for a in (-1, 1)]
    for a in (-1, 1): r = Rope(turns((0, a*.30, R0+.028), (.049, 0, 0), (0, 0, .068), 4, (0, .012, 0), .55, 22), .0055, 8900+a, .75); r.life = l; B.add(r)
    end = 2.06; an = 0.0
    for _ in range(60): an = math.asin((R0+.050*math.cos(an)-.0225*math.cos(an))/end)
    M = B.P[k:]; tilt(M, an, C, l); low = min(float(q.warp(q.surf(g[0], g[1].reshape(-1, 3), False)[0].astype(np.float64))[:, 2].min()) for q in M if hasattr(q, 'warp') for g in q.grids(1, False)); return B.P
