"""A window shutter: three boards, two ledges on the front, two eyes for the pins, a turning latch."""
import math, numpy as np
from fine import AGE, Rope, Life, nail, noise, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench
from fine import Part, at
WOOD, FOOT = 'weathered_brown_planks', .02
X, H, T = .50, .96, .022
def life():
    L = Life(24); R = L.R; y = -T/2
    L.sun((.1, -1, .35), .95).runs(H-.17, .12, .75, 65, GRIME, lambda w, n: n[:, 1] < -.5).runs(.17, .10, .8, 65, GRIME, lambda w, n: n[:, 1] < -.5)                                          # 1 2
    L.add(POLISH, lambda w, n: .9*np.clip(1-np.abs(w[:, 0]-X/2)/.03, 0, 1)*np.exp(-((w[:, 2]-.36)/.10)**2), .0008)                                                                    # 3
    L.add(RAW, lambda w, n: .5*np.clip(1-np.abs(np.hypot(w[:, 0]-.19, w[:, 2]-.48)-.052)/.008, 0, 1)*(n[:, 1] < -.5)*np.clip(.5+noise(w, 60, 4), 0, 1), .0010)                              # 4
    L.add(DARK, lambda w, n: .7*np.clip(1-w[:, 2]/.06, 0, 1)*np.clip(.6+noise(w, 25, 3), 0, 1)).add(WEAR, lambda w, n: .8*np.clip(1-w[:, 2]/.012, 0, 1)*np.clip(.3+1.5*noise(w, 50, 7), 0, 1), .003); return L
def parts():
    B = Bench(24, life(), WOOD, (.78, 1.05), (.18, .40)); u = B.u; W = np.array([.172, .150, .170]); W *= (X-.008)/W.sum(); x = -X/2; mids = []
    for i, w in enumerate(W):
        m = x+w/2; x += w+.004; mids.append(m); h = H-(0, .007, .003)[i]
        def form(p, i=i, h=h): q = p.copy(); c = np.stack([p[:, 1]+i, p[:, 1]*0, p[:, 2]*.4], 1); q[:, 0] += np.clip(1-(p[:, 0]+h/2)/.03, 0, 1)*AGE['deep']*.007*np.clip(noise(c, 30, 4)+.2, 0, 1); return q
        B.board((h, w, T), (m, 0, H-h/2), (0, 0, 1), (1, 0, 0), form=form, segs=18, cross=5, strip=(5, 2, 8)[i], dents=14, back=1.0, splits=[(h/2, u(-.04, .04), h/2-u(.1, .25), .0018, .011), (-h/2, u(-.04, .04), -h/2+u(.08, .3), .0018, .011)])
    for j, z in enumerate((.20, .77)):
        b = B.board((X-.03, .082, .020), (0, -T/2-.010, z), (1, 0, 0), (0, 0, 1), segs=10, edge=.004)
        for i, m in enumerate(mids):
            for e in (-1, 1): nail(b, m+e*.026, e*.017, 1, 7000+j*50+i*4+e, .0052)
        a = np.linspace(-2.6, 2.6, 16); B.iron([(-X/2+.075, -T/2-.0225, z)]+[(-X/2+.075-.065*t, -T/2-.0225, z) for t in (.35, .7, 1)]+[(-X/2-.007-.0135*math.cos(t), -T/2-.0095+.0135*math.sin(t), z) for t in a][1:-3], (0, 0, 1), .026, .0042, segs=30)
        q = B.P[-1]; L = q.size[0]; [nail(q, -L/2+k, 0, -1, 7300+j*9+i, .005) for i, k in enumerate((.016, .046))]
    b = B.board((.115, .030, .016), (.19, -T/2-.008, .48), (.35, 0, 1), (1, 0, -.35), segs=6, edge=.005, tone=(.62, .05), tool='adze', splits=[]); nail(b, 0, 0, 1, 7500, .0075); return B.P
