"""One length of fence: three split rails tied to two posts with bark. Runs along X."""
import math, numpy as np
from fine import Rope, Life, noise, stick, turns, cloven, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
WOOD, FOOT, BARK, CAGE = 'wood_planks', .10, True, .014
X = 1.9
def parts():
    R = np.random.default_rng(17); u = lambda a, b: float(R.uniform(a, b)); L = Life(15); P = []; posts = []
    for i, a in enumerate((-1, 1)):
        h = (1.16, 1.09)[i]; tilt = (.35, -.5)[i]
        def top(p, h=h, tilt=tilt): q = p.copy(); q[:, 0] = np.minimum(p[:, 0], h/2-.03+tilt*p[:, 1]+.25*p[:, 2]+.004*noise(p*[0, 1, 1], 60, 4)); q[:, 1:] *= (1-.16*np.exp(-((p[:, 0]+h/2-.03)/.05)**2))[:, None]; return q          # 4 5
        s = stick((a*X/2, 0, 0), (a*(X/2+.02), a*.018, h), .054, .046, 900+i, .010, 5, wood=WOOD, tone=(.74, .4), life=L, form=top, bark=lambda th, t: np.clip((.93-t)*30, 0, 1)*np.clip((t-.05)*20, 0, 1), around=18, segs=22, dents=14); P.append(s); s.mid = lambda z, s=s, h=h: s.warp(np.array([[z-h/2, 0, 0]]))[0]; posts.append(s)
        c = s.mid(h-.03); L.split(c+(-.05, -.02, 0), c+(.0, -.02, -.0), .002, .012, (0, 0, 1)); L.split(c+(.01, -.045, .02), c+(.012, -.05, -.26), .0022, .010, (0, -1, 0))
    L.sun((.1, -.35, 1), .85)                                                                                                                                                  # 3
    L.ground(.10, .9).add(DARK, lambda w, n: .8*np.clip(1.2-w[:, 2]/.10+.4*noise(w, 14, 5), 0, 1), .001)
    for i, (z, r) in enumerate(((.30, .040), (.63, .043), (.95, .042))):
        s = (-1, 1, -1)[i]; new = i == 1; e = (u(.13, .21), u(.13, .21)); m0, m1 = posts[0].mid(z), posts[1].mid(z+u(-.02, .02)); y = s*(.047+r*.74); a = m0+(-e[0], y, u(-.02, .02)); b = m1+(e[1], y, u(-.02, .02))
        sh, bk = cloven(r*1.45, (0, r*.62) if i % 2 else (r*.2, r*.62), [(-math.pi/2, r*.62), (math.pi+.35, r*.92)]) if i != 0 else cloven(r*1.2, (0, -r*.3), [(math.pi/2, r*.72)])
        q = stick(a, b, r, r*.9, 920+i, (.012, .008, .010)[i], 2, wood=WOOD, tone=(1.22, .25) if new else ((.82, 0, .74)[i], .35), life=L, around=20, segs=26, dents=34, rough=1.1, edge=.006); g = q.shape; q.shape = lambda th, t, g=g, sh=sh, k=i: g(th, t)*sh(th, t)*(1+.05*np.sin(7*t+k)+.03*np.sin(17*t+2*k)); q.warp = lambda p, w=q.warp, d=(0, .010, .028)[i], l=q.size[0]: w(p)-np.stack([p[:, 0]*0, p[:, 0]*0, d*(1-(2*p[:, 0]/l)**2)], 1)
        if new: q.bark = lambda th, t, bk=bk: bk(th, t)*np.clip(np.sin(9*t+1)*3+1.2, 0, 1)
        P.append(q); f = lambda x, h=0, q=q: q.warp(np.array([[x, 0, 0]]))[0]+(0, 0, h)
        if i == 2: L.rub([f(-.28, r*.8), f(.0, r*.8), f(.26, r*.8)], .045, 1.0, .0022)                                                                                          # 1
        if i == 0: L.rub([f(-.7, 0), f(0, 0), f(.7, 0)], .040, .65).drag(f(0, 0)+(0, -r, 0), (1, 0, .02), (0, 0, .025), (0, -1, 0), 40, .5, (.0006, .001), (.0001, .0004), .04)          # 2
        for j in range(3): x = -.85+j*.58+u(0, .12); c = f(x, r*.5); L.split(c+(0, s*r*.6, 0), c+(u(.18, .42), s*r*.6, u(-.006, .006)), u(.0012, .0024), u(.005, .010), (0, s, .25), True)
        for m, xe in ((m0, a), (m1, b)):
            m = m+(0, 0, (a if m is m0 else b)[2]-m[2]); Rp = .054-.008*z/posts[0].size[0]; far = abs(y)+r*.8; yc = s*(far-Rp)/2; dy = (far+Rp)/2+.004
            for k in (-1, 1): t = Rope(turns(m+(0, yc, 0), (.053, 0, k*(r*1.02+.003)), (0, dy, 0), 2, (-.0085*k, 0, .0085), .62, 30), .0052, 960+i*8+k*2+(m[0] > 0), .72); t.life = Life(4).add(BLEACH, lambda w, n: .7*np.clip(.5+noise(w, 20, 2), 0, 1)); P.append(t)
            L.runs(m[2]-.04, .12, .8, 60, GRIME, lambda w, n, x0=m[0]: np.abs(w[:, 0]-x0) < .07)
    return P
