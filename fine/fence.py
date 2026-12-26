"""One length of fence: three split rails tied to two posts with bark. Runs along X."""
import math, numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from fine import Rope, Life, noise, stick, cloven, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
WOOD, FOOT, BARK, CAGE = 'wood_planks', .10, True, .014
X = 1.9
def wood(*solids):
    """the surfaces of the finished post and rail, to lay cords on"""
    V, F = [], []
    for s in solids:
        for sec, p, uv, sz in s.grids(.004, True):
            a, b = p.shape[:2]; o = s.surf(sec, p.reshape(-1, 3), True)[0]; i = np.arange(a*b).reshape(a, b)+len(V)
            V += s.warp(o.astype(np.float64)).tolist(); F += np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4).tolist()
    return BVHTree.FromPolygons(V, F)

def wrap(T, o, u, v, n, shift, r, over=0.0, m=44):
    """n turns of a cord of radius r drawn tight: each turn is the convex outline of the wood in its own plane, the cord lies on it"""
    o, u, v, shift = [np.asarray(q, float) for q in (o, u, v, shift)]; u = u/np.linalg.norm(u); v = v/np.linalg.norm(v); A = np.linspace(0, 2*math.pi, m, endpoint=False); D = np.stack([np.cos(A), np.sin(A)], 1); rows = []
    for turn in range(n+1):
        c = o+shift*(turn-n/2); P = []
        for x, y in D:
            d = u*x+v*y; hit = T.ray_cast(Vector(c+d*.16), Vector(-d), .16)[0]
            if hit is not None: q = np.array(hit)-c; P.append((float(q.dot(u)), float(q.dot(v))))
        P.sort(); H = []
        for seq in (P, P[::-1]):
            h = []
            for q in seq:
                while len(h) > 1 and (h[-1][0]-h[-2][0])*(q[1]-h[-2][1])-(h[-1][1]-h[-2][1])*(q[0]-h[-2][0]) <= 0: h.pop()
                h.append(q)
            H += h[:-1]
        H = np.array(H); E = np.roll(H, -1, 0)-H; rad = []
        for d in D:
            den = d[0]*E[:, 1]-d[1]*E[:, 0]; ok = np.abs(den) > 1e-12; t = np.where(ok, (H[:, 0]*E[:, 1]-H[:, 1]*E[:, 0])/np.where(ok, den, 1), -1); w = np.where(ok, (H[:, 0]*d[1]-H[:, 1]*d[0])/np.where(ok, den, 1), -1)
            good = (t > 0) & (w >= -1e-6) & (w <= 1+1e-6); rad.append(t[good].max() if good.any() else .05)
        rows.append(np.array(rad)+r*.8)
    out = []
    for i in range(m*n+1):
        f = i/m; k = min(int(f), n-1); j = i % m; rad = rows[k][j]*(1-(f-k))+rows[k+1][j]*(f-k)+over*math.sin(A[j])**4
        out.append(o+shift*(f-n/2)+(u*D[j, 0]+v*D[j, 1])*rad)
    return out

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
            m = m+(0, 0, (a if m is m0 else b)[2]-m[2]); Rp = .054-.008*z/posts[0].size[0]; far = abs(y)+r*.8; yc = s*(far-Rp)/2; T = wood(posts[0] if m[0] < 0 else posts[1], q)
            for k in (-1, 1): t = Rope(wrap(T, m+(0, yc, 0), (.053, 0, k*(r*1.02+.003)), (0, 1, 0), 2, (-.0085*k, 0, .0085), .0052, .008 if k > 0 else 0), .0052, 960+i*8+k*2+(m[0] > 0), .72); t.life = Life(4).add(BLEACH, lambda w, n: .7*np.clip(.5+noise(w, 20, 2), 0, 1)); P.append(t)
            L.runs(m[2]-.04, .12, .8, 60, GRIME, lambda w, n, x0=m[0]: np.abs(w[:, 0]-x0) < .07)
    return P
