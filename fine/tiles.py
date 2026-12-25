"""Roof tiles ready for use: three broad flat ones with raised borders and two arched ones, stacked."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, nail, noise, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, soft
WOOD, FOOT, CLAY = 'wood_planks', .02, True
X, Y, T = .46, .34, .019
TURN = np.array([[.8, .36, .48], [-.6, .48, .64], [0, -.8, .6]])
def life(): L = Life(55); L.add(BLEACH, lambda w, n: .85*np.clip((noise(w, 9, 3)+.55*noise(w@TURN, 27, 4)+.45*noise(w, 71, 8)+.40*noise(w@TURN, 190, 9)-.55)*4, 0, 1)*(n[:, 2] > .2)).add(DARK, lambda w, n: .6*np.clip(noise(w, 5, 5)*1.8, 0, 1)); L.drag((0, 0, .1), (1, .1, 0), (0, .15, 0), (0, 0, 1), 20, .2, (.0007, .0012), (.0002, .0006), .3); return L.ground(.03, .8)          # 1 2 3
def parts():
    l = life(); B = Bench(55, l); u = B.u; P = B.P
    for i in range(3):
        a = math.radians(u(-3.5, 3.5)); tone = (u(.85, 1.1), u(.05, .30)); o = np.array([u(-.012, .012), u(-.010, .010), T/2+i*(T+.0215)+.0002]); x = (math.cos(a), math.sin(a), 0); y = (-math.sin(a), math.cos(a), 0)
        def form(p, i=i): q = p.copy(); e = np.clip((np.abs(p[:, 1])-Y/2+.030)/.007, 0, 1); q[:, 2] += np.where(p[:, 2] > 0, .020*e*e*(3-2*e), 0); q[:, 2] += .0012*np.sin(p[:, 0]*9+i)*0; c = np.stack([p[:, 1], p[:, 0]*0+i, p[:, 0]*0], 1); q[:, 0] -= np.clip((p[:, 0]-X/2+.03)/.03, 0, 1)*(.012*np.clip(noise(c, 9, 7+i)-.15, 0, 1)*4); return q
        P.append(Part('box', (X, Y, T), at(x, y, (0, 0, 1), o, 0, u(-.15, .15), X), 5500+i, mat='clay', form=form, edge=.0045, segs=12, cross=26, tone=tone, life=l, dents=8))
    z = 3*(T+.0215)
    for j, (yy, a) in enumerate(((-.085, .05), (.088, -.09))):
        W, r = .235, .078; x = (math.cos(a), math.sin(a), 0); y = (-math.sin(a), math.cos(a), 0); f = at(x, y, (0, 0, 1), (u(-.02, .02), yy, z-.0100), 0, 0, X)
        def warp(p, f=f): t = -p[:, 1]/r; k = r*(1-.10*(p[:, 0]/X))+p[:, 2]; return f(np.stack([p[:, 0], -k*np.sin(t), k*np.cos(t)-r*math.cos(W/2/r)+.0085], 1))
        def fm(p, j=j): q = p.copy(); c = np.stack([p[:, 1], p[:, 0]*0+j, p[:, 0]*0], 1); q[:, 0] += np.clip((-p[:, 0]-X/2+.03)/.03, 0, 1)*.030*np.clip(noise(c, 13, 17+j)-.1, 0, 1); return q
        P.append(Part('box', (X, W, .014), warp, 5510+j, mat='clay', form=fm, edge=.004, segs=8, cross=16, tone=(u(.85, 1.1), u(.05, .3)), life=l, dents=6))
    return P
