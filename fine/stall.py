"""The frame of a market stall: four posts in the ground, rails tied on, a counter of planks, a front board, hooks. Without cloth."""
import math, numpy as np
from fine import AGE, Rope, Life, nail, noise, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench
WOOD, FOOT = 'wood_planks', .10
X, Y, H, C = 2.10, 1.15, 2.20, .86
def life():
    L = Life(25); R = L.R; U = (0, 0, 1); y = -Y/2-.03
    L.add(POLISH, lambda w, n: .9*np.clip(1-np.abs(w[:, 1]-y+.02)/.10, 0, 1)*np.clip(.65+noise(w*[1, 0, 0], 3, 2), 0, 1)*(np.abs(w[:, 2]-C) < .05), .0006)                                                                       # 1
    for x, yy, r in ((-.55, -.1, .10), (-.30, -.15, .085), (.50, .1, .12)): L.ring((x, yy, C), r, U, .5)                                                                                                               # 2
    L.drag((.1, 0, C), (1, .25, 0), (0, .30, 0), U, 60, .40, (.0008, .0014), (.0002, .0008), .35).spill([(.72, -.2, C), (.76, -.45, C)], .05, .6)                                                                              # 3
    for a in (-1, 1): L.rub([(a*X/2, -Y/2, 1.05), (a*X/2, -Y/2, 1.45)], .06, .8)                                                                                                                                      # 4
    L.sun((.1, -.5, 1), .85); L.ground(.18, .9); L.runs(C-.03, .12, .6, 40, GRIME, lambda w, n: n[:, 1] < -.4); return L
def parts():
    B = Bench(25, life(), tone=(.60, .90), grey=(.15, .35)); u = B.u; top = {}
    for a in (-1, 1):
        for b in (-1, 1): h = H-(.22 if b > 0 else 0); B.pole((a*X/2, b*Y/2, 0), (a*X/2+u(-.02, .02), b*Y/2+u(-.02, .02), h), .036, .028, .016, 7, around=16, dents=24); q = B.P[-1]; top[a, b] = lambda z, q=q, h=h: q.warp(np.array([[z/h*q.size[0]-q.size[0]/2, 0, 0]]))[0]
    zt = {-1: H-.09, 1: H-.31}
    def tie(c, r1, r2, k):          # a square lashing: round the post, over the rail
        r = Rope(turns(c, (r1+.0045, 0, 0), (0, r2+.0045, 0), 4, (0, 0, .0095), .8, 20), .0046, k, u(.85, 1.1)); r.life = Life(k % 97).add(GRIME, lambda w, n: .4*np.clip(.4+noise(w, 30, 2), 0, 1)); B.add(r)
    for b in (-1, 1):
        p, q = top[-1, b](zt[b]), top[1, b](zt[b]); d = np.array([0, b*.052, 0]); B.pole(p+d-(.13, 0, 0), q+d+(.13, 0, 0), .025, .021, .010, 5, around=14)
        for i, c in enumerate((p, q)): tie(c+(0, b*.024, .034), .034, .058, 8600+i+b*5); tie(c+(0, b*.024, -.034), .034, .058, 8620+i+b*5)
    for a in (-1, 1):
        p, q = top[a, -1](zt[-1]+.030), top[a, 1](zt[1]+.030); d = (q-p)/np.linalg.norm(q-p); o = np.array([-a*.050, 0, 0]); B.pole(p+o-d*.12, q+o+d*.12, .023, .019, .008, 4, around=14)
        p, q = top[a, -1](C-.075), top[a, 1](C-.075); B.pole(p-(0, .11, 0), q+(0, .09, 0), .024, .022, .004, 3, around=14)
    y = -Y/2-.075
    for i, w in enumerate((.215, .190, .230, .205, .200)):
        m = y+w/2; y += w+.006
        if i == 4: w -= .02
        inner = i in (1, 2, 3); L = X+.16 if inner else X-.085
        b = B.board((L+u(-.03, .03), w, .028), (u(-.015, .015), m, C-.014-.024), (1, 0, 0), (0, 1, 0), segs=26, cross=3, edge=.0035, dents=18, strip=(3, 1, 6, 2, 7)[i], form=lambda p, k=i: np.stack([p[:, 0], p[:, 1]+.004*noise(np.stack([p[:, 0], p[:, 0]*0+k, p[:, 0]*0], 1), 4, k), p[:, 2]], 1), splits=[(L/2-.015, u(-.05, .05), L/2-u(.2, .4), .002, .012)])
    f = B.board((X-.09, .24, .022), (0, -Y/2-.004, C-.185), (1, 0, 0), (0, 0, 1), segs=18, cross=3, tone=(.78, .32)); s = B.board((X-.09, .20, .022), (0, -Y/2-.004, C-.41), (1, 0, 0), (0, 0, 1), segs=18, cross=2, tone=(.68, .28))
    for a in (-1, 1): B.board((.56, .06, .024), (a*(X/2-.13), -Y/2+.019, C-.31), (0, 0, 1), (1, 0, 0), segs=6); [nail(q, a*(X/2-.13), e*.05, 1, 8800+int(e*3)+a*7+j*40, .0062) for j, q in enumerate((f, s)) for e in (-1, 1)]; [B.pole((a*(X/2-.13), -Y/2+.02, z), (a*X/2, -Y/2, z), .011, .011, .001, 0, around=9) for z in (C-.10, C-.50)]
    return B.P
