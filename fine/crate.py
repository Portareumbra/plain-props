"""A market crate: rough boards nailed to corner posts, battens, rope handles. Open at the top."""
import math, numpy as np
from fine import Part, Rope, Life, at, nail, noise, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
WOOD, FOOT = 'wood_planks', .055
def life(X, Y, H):
    """the numbers are those of crate.md"""
    L = Life(3); F, S, U = (0, -1, 0), (1, 0, 0), (0, 0, 1); y = -Y/2
    L.rub([(-.17, y, H), (.13, y, H)], .030, .95).rub([(-.12, y+.01, H-.02), (.09, y+.01, H-.02)], .045, .6)          # 1
    for a in (-1, 1): x = a*X/2; L.rub([(x, -.10, H), (x, .10, H)], .026, .9).rub([(x, -.075, H*.70-.03), (x, 0, H*.70-.085), (x, .075, H*.70-.03)], .017, .9, .0012)      # 2
    L.drag((.02, y, .055), (1, 0, .02), (0, 0, .05), F, 22, .42, fan=.05).drag((.24, y, .08), (1, 0, .25), (0, 0, .07), F, 14, .16, depth=(.0003, .0009)).drag((X/2, 0, .05), (0, 1, .03), (0, 0, .045), S, 16, .26)        # 3
    for c in ((X/2, y, .02), (-X/2, y, .02), (X/2, y, H), (X/2, -y, .02), (X/2, y, .20)): L.knock(c, .017, .0035)
    L.scratch((-.30, y, .39), (.21, y, .27), .0010, .0005, F, .006).scratch((-.27, y, .385), (.10, y, .30), .0008, .0003, F, .004).scratch((.02, y, .36), (.33, y, .41), .0009, .0004, F, .003).drag((-.12, y, .27), (1, 0, -.24), (.18, 0, .09), F, 16, .16, fan=.22).drag((X/2, .02, .30), (0, 1, .4), (0, .16, .08), S, 12, .12, fan=.5)      # 4
    for z in (H-.105, H-.215, H-.325): L.runs(z, .055, .75, 55)                                                      # 7
    L.ground(.060, .85)
    L.sun((.15, -.55, .85), .95, lambda w, n: np.clip((w[:, 2]-.10)/.30, 0, 1)*np.where((np.abs(w[:, 0]) < X/2-.022) & (np.abs(w[:, 1]) < Y/2-.022), .15, 1))       # 8
    L.spill([(-.215, y+.02, H), (-.213, y, H-.05), (-.218, y, H-.14), (-.214, y, H-.25)], .010, .9).spill([(-.196, y+.01, H), (-.198, y, H-.04), (-.194, y, H-.13)], .007, .8).spill([(-.23, y+.02, H-.002), (-.19, y+.01, H-.006)], .017, .85).ring((-.15, .05, .031), .062).ring((.12, -.04, .031), .062)       # 9
    return L
def parts():
    R = np.random.default_rng(5); u = lambda a, b: float(R.uniform(a, b)); X, Y, H, T, n = .74, .46, .44, .019, 4; q = .036; P = []; w = (H-.012-.004*(n-1))/n; k = [100]; use = list(R.permutation(9)); l = life(X, Y, H)
    def add(size, x, y, z, o, nails=(), down=(0, -1), **a):
        k[0] += 1; b = Part('box', size, at(x, y, z, o, u(-.0012, .0012), u(-.35, .35), size[0]), k[0], wood=WOOD, strip=int(use[k[0] % 9]), nails=nails, dents=int(R.integers(6, 14)), **{'cracks': int(R.integers(0, 3)), 'edge': .0028, 'back': .7, 'wander': .0011, 'segs': int(size[0]/.036), 'tool': 'adze', 'tone': (u(.62, 1.02), u(.02, .30)), **a}, life=l); b.down = down; P.append(b)
        for i, (nx, ny, nz) in enumerate(nails): nail(b, nx, ny, nz, k[0]*10+i)
    W = np.array([.112, .096, .108, .102]); W *= (H-.012-.004-.016-.006)/W.sum(); gap = [.004, .016, .006]; z0 = .012          # 6: the second board is a new one, too narrow
    for i in range(n):
        w = W[i]; z = z0+w/2; z0 += w+(gap+[0])[i]; d = u(-.003, .003); new = i == 1
        for s in (-1, 1):
            L = X+u(-.012, .012); front = s == -1; tilt = u(-.007, .007); N = [(e*(X/2-T-q/2)+u(-.004, .004), f*w*.27+u(-.006, .006), 1) for e in (-1, 1) for f in (-1, 1)]; 
            def form(p, L=L, w=w, front=front, i=i):
                q = p.copy(); x, y = p[:, 0], p[:, 1]
                if front and i == n-1: q[:, 1] -= (.0075*np.exp(-((x+.02)/.17)**2)+.002*np.sin(x*11+1))*np.clip(y/w*2, 0, 1)                    # 1
                if front and i == 2: c = L/2-.052+(y+w/2)*1.05+.007*noise(np.stack([y*0, y, p[:, 2]*.3], 1), 95, 3)+.004*noise(np.stack([y*0, y, p[:, 2]*.3], 1), 330, 4); q[:, 0] = np.minimum(x, np.where(y < -w/2+.050, c, 9))       # 5: the corner that broke off
                return q
            sp = [(e*L/2, f*w*.27+u(-.004, .004), e*(L/2-u(.09, .24)), u(.0011, .0021), u(.004, .008)) for e in (-1, 1) for f in (-1, 1) if u(0, 1) < (.75 if front else .4) and not (new or front and i == 2 and e == 1)]          # 5
            add((L, w, T), (-s, 0, tilt*(i in (1, 2))), (tilt*(i in (1, 2))*s, 0, 1), (0, s, 0), (d, s*(Y/2-T/2)+s*u(-.0010, .0008), z), N, form=form if front else None, splits=sp, cross=(18 if i == 2 else 6) if front else 1, **({'tone': (1.34, .22), 'cracks': 0} if new and front else {}))
            L = Y-2*T-.002; N = [(e*(L/2-q/2)+u(-.004, .004), f*w*.27+u(-.006, .006), 1) for e in (-1, 1) for f in (-1, 1)]; 
            def form2(p, w=w): q = p.copy(); q[:, 1] -= .006*np.exp(-(p[:, 0]/.085)**2)*np.clip(p[:, 1]/w*2, 0, 1); return q             # 2
            add((L, w, T), (0, s, 0), (0, 0, 1), (s, 0, 0), (s*(X/2-T/2), 0, z), N, form=form2 if i == n-1 else None, splits=[(e*L/2, f*w*.27, e*(L/2-u(.07, .17)), u(.0010, .0018), .005) for e in (-1, 1) for f in (-1, 1) if u(0, 1) < .45])
    for a in (-1, 1):
        for b in (-1, 1): add((H-.03, q, q), (0, 0, 1), (1, 0, 0), (0, 1, 0), (a*(X/2-T-q/2-.0001), b*(Y/2-T-q/2-.0001), .012+(H-.03)/2), segs=8, back=1, fine=.7)
    m = 4; bw = (Y-2*T-.004)/m-.003
    for i in range(m): add((X-2*T-.004, bw, .016), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, -(Y-2*T-.004)/2+(bw+.003)*(i+.5), .022), segs=12, back=.45)
    for a in (-1, 1): add((Y*.97, .055, .018), (0, 1, 0), (-1, 0, 0), (0, 0, 1), (a*X*.31, 0, .0045), segs=12, back=1, fine=.6)
    for a in (-1, 1):
        x = a*(X/2+.0045); z = H*.70; h = .085; L = []
        for t in np.linspace(0, 1, 15)[::-1]: L.append((a*(X/2+.013), -h-.013*math.cos(9.5*t), z+.013*math.sin(9.5*t)-.002))
        L = L[:-1]+[(x+a*(.010+.030*math.sin(math.pi*t)), -h+2*h*t, z-.075*math.sin(math.pi*t)**.75) for t in np.linspace(0, 1, 22)]+[(a*(X/2+.013), h+.013*math.cos(9.5*t), z+.013*math.sin(9.5*t)-.002) for t in np.linspace(0, 1, 15)[1:]]
        P.append(Rope(L, .0078, 500+a, u(.9, 1.1))); P[-1].life = Life(40).rub([(x+a*.03, -.03, z-.07), (x+a*.03, .03, z-.07)], .035, 1.0).ground(.05)
    return P
