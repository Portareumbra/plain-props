"""A plank door leaf: five boards, three ledges behind, two strap hinges, a pull ring."""
import math, numpy as np
from fine import AGE, Rope, Life, nail, noise, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench
WOOD, FOOT = 'weathered_brown_planks', .10
X, H, T = .92, 1.94, .032
def life():
    L = Life(23); R = L.R; F = (0, -1, 0); y = -T/2; front = lambda w, n: n[:, 1] < -.5
    L.add(POLISH, lambda w, n: np.exp(-((w[:, 0]-.33)/.075)**2-((w[:, 2]-1.02)/.14)**2), .0006, .25).add(GRIME, lambda w, n: .5*np.exp(-((w[:, 0]-.34)/.12)**2-((w[:, 2]-1.02)/.22)**2)*np.clip(.5+noise(w, 14, 2), 0, 1)*front(w, n))        # 1
    L.drag((.20, y, .38), (.12, 0, 1), (.11, 0, 0), F, 34, .30, (.0008, .0015), (.0004, .0013), .10)                                                                                    # 2
    L.ground(.17, .9).add(DARK, lambda w, n: .8*np.clip(1-w[:, 2]/(.10+.05*noise(w*[1, 1, 0], 14, 3)), 0, 1)).add(WEAR, lambda w, n: np.clip(1-w[:, 2]/.02, 0, 1)*np.clip(.3+1.5*noise(w, 50, 7), 0, 1), .004)                      # 3
    L.sun((.1, -1, .3), .85, lambda w, n: np.clip((w[:, 2]-.25)/.6, .1, 1))                                                                                                             # 4
    for z in (.42, 1.55): L.runs(z-.03, .16, .7, 60, DARK, lambda w, n: front(w, n)*(w[:, 0] < .2))                                                                                        # 5
    for _ in range(16): kz = R.uniform(.05, .8); L.knock((R.uniform(-.4, .4), y, kz+.14 if abs(kz-.42) < .065 else kz), R.uniform(.006, .016), R.uniform(.001, .003))      # never on the strap
    L.add(WEAR, lambda w, n: .8*np.clip(1-np.abs(w[:, 0]-X/2)/.010, 0, 1)*np.exp(-((w[:, 2]-1.0)/.35)**2)*np.clip(.6+noise(w, 20, 3), 0, 1), .0015); return L
def parts():
    B = Bench(23, life(), WOOD, (.72, .98), (.10, .30)); u = B.u; W = np.array([.192, .165, .206, .172, .185]); W *= (X-.012)/W.sum(); x = -X/2; ends = []; mids = []
    for i, w in enumerate(W):
        m = x+w/2; x += w+.003; mids.append(m); h = H-(.018 if i == 2 else 0)
        def form(p, i=i, h=h): q = p.copy(); c = np.stack([p[:, 1]+i, p[:, 1]*0, p[:, 2]*.4], 1); s = np.clip(1-(p[:, 0]+h/2)/.05, 0, 1); q[:, 0] += s*AGE['deep']*(.010*np.clip(noise(c, 22, 4)+.3, 0, 1)+.006*np.clip(noise(c, 75, 5), 0, 1)); return q          # 3
        B.board((h, w, T), (m, 0, H-h/2), (0, 0, 1), (1, 0, 0), form=form, segs=30, cross=6, strip=(1, 4, 7, 3, 9)[i], dents=22, back=1.0, edge=.0035, splits=[(-h/2, u(-.05, .05), -h/2+u(.2, .5), .0022, .016)]+([(h/2, u(-.04, .04), h/2-u(.12, .3), .0016, .010)] if i % 2 else []))
    for j, z in enumerate((.25, .98, 1.72)):
        b = B.board((X-.07, .115, .026), (0, T/2+.013, z), (1, 0, 0), (0, 0, -1), segs=14)
        for i, m in enumerate(mids):
            for e in (-1, 1): nail(b, m+e*.03, e*.026, 1, 7000+j*50+i*4+e)
    for j, z in enumerate((.42, 1.55)):
        wd = lambda t: .044-.018*t+.026*np.exp(-((t-.955)/.035)**2); b = B.iron([(-X/2-.004, -T/2-.0026, z), (.18, -T/2-.0026, z+.002)], (0, 0, 1), wd, .0052, segs=26); L = X/2+.184
        for i, t in enumerate((.05, .22, .42, .62, .82)): nail(b, t*L-L/2, .004*(-1)**i, -1, 7600+j*20+i, .0068)
        B.add(__import__('fine').Part('cyl', (.062, .0115), __import__('fine').at((0, 0, 1), (1, 0, 0), (0, 1, 0), (-X/2-.012, -T/2-.004, z)), 7700+j, mat='iron', edge=.002, around=12, segs=2, life=B.life))
    p = B.iron([(.34, -T/2-.0022, .965), (.34, -T/2-.0022, 1.085)], (1, 0, 0), lambda t: .030+.016*np.cos((t-.5)*7)**2, .0044, segs=10); [nail(p, e*.050, 0, -1, 7800+e, .0055) for e in (-1, 1)]
    a = np.linspace(0, 2*math.pi, 30); B.iron([(.34+.042*math.sin(t), -T/2-.012-.010*(1-math.cos(t))/2, 1.030-.042+.042*math.cos(t)) for t in a], (0, 1, 0), .0095, .0095, segs=30, edge=.003)
    B.iron([(.34, -T/2-.002, 1.030), (.34, -T/2-.021, 1.030)], (1, 0, 0), .017, .010, segs=3, edge=.003); return B.P
