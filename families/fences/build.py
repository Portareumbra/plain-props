"""Fences: wattle hurdles, split rails, pales. One length, runs along X, foot at z 0. make(seed) -> one object."""
import math, random
import parts as p, more as m
from mathutils import Vector

def make(seed):
    R = random.Random(seed*3331+7); u = R.uniform; kind = ('wattle', 'rails', 'pales')[seed % 3]; grey = u(0, 1) < .6
    c = (.27, .235, .19) if grey else (.22, .135, .07); wood = p.material('wood_old' if grey else 'wood', c, .88); bark = p.material('bark', (.13, .09, .06), .95); cut = p.material('wood_bare', (.42, .30, .17), .8); B = []; k0 = [seed*37]
    def s(): k0[0] += 1; return k0[0]
    X = u(1.6, 2.3); H = {'wattle': u(.75, 1.15), 'rails': u(.95, 1.2), 'pales': u(.85, 1.25)}[kind]
    def stick(a, b, r0, r1, mat, bow=.012, steps=8, n=12, point=False):
        a, b = Vector(a), Vector(b); d = (b-a).normalized(); q = d.orthogonal().normalized(); v = d.cross(q); z = s(); L = (b-a).length; P = [a+(b-a)*k/n+(q*m.n1(k*.33, z)+v*m.n1(k*.33+7, z))*bow*L for k in range(n+1)]; W = [r0+(r1-r0)*k/n+.0012*m.n1(k*1.7, z+1) for k in range(n+1)]
        if point: P.append(P[-1]+d*r1*2.6); W.append(r1*.22)
        o = p.tube('stick', P, W, mat, steps=steps, wobble=.0012, seed=z)
        o.data.materials.append(cut)
        for f in o.data.polygons:
            if len(f.vertices) > 4 or (point and f.index >= n*steps): f.material_index = 1
        B.append(o)
    if kind == 'wattle':
        S = 2*round(X/u(.17, .22)/2)+1; dx = X/(S-1); r = u(.013, .018); tops = [H+u(.02, .11) for _ in range(S)]
        for k in range(S): stick((-X/2+k*dx, 0, 0), (-X/2+k*dx+u(-.012, .012), u(-.008, .008), tops[k]), r, r*.78, bark if u(0, 1) < .6 else wood, .008, 9, 12, True)
        z = u(.035, .07); i = 0; ph = R.randint(0, 1)
        while z < H-.02:
            w = u(.0065, .0105); N = (S-1)*6; a0 = -dx*u(.15, .30); a1 = X+dx*u(.15, .30); P = []; zz = s()
            for j in range(N+7):
                x = a0+(a1-a0)*j/(N+6); P.append((-X/2+x, (r*.86+w*.72)*math.cos(math.pi*(x/dx+i+ph)), z+.006*m.n1(x*2.2, zz)+.002*m.n1(x*9, zz)))
            t = R.random() < .5; o = p.tube('withe', P, [w*(1.12-.42*(j if t else len(P)-1-j)/len(P)) for j in range(len(P))], bark if u(0, 1) < .35 else wood, steps=6, wobble=.0008, seed=zz); B.append(o); z += w*1.75; i += 1
    elif kind == 'rails':
        r = u(.040, .055); ends = [-X/2, X/2]
        for x in ends: stick((x, 0, 0), (x+u(-.03, .03), u(-.02, .02), H+u(.03, .14)), r, r*.86, bark if u(0, 1) < .5 else wood, .006, 13, 14)
        n = 3 if H > 1.02 else 2
        for k in range(n):
            z = H*(k+.62)/n+u(-.03, .03); y = r*u(.80, .95)*(1 if (k+seed) % 2 else -1); w = u(.024, .034); stick((-X/2-u(.10, .2), y, z+u(-.03, .03)), (X/2+u(.10, .2), y, z+u(-.04, .04)), w*1.1, w*.85, wood, .010, 9, 18)
            for x in ends:                                        # tied with withe rope, three turns
                B.append(m.ring('tie', [(x+(r+.007)*1.06*math.cos(2*math.pi*j/28)*.98, (r+w*.95+.004)*math.sin(2*math.pi*j/28)+y*.42, z+.034*math.cos(2*math.pi*j/28)*.5) for j in range(28)], .0062, cut, 6)); B.append(m.ring('tie', [(x+(r+.007)*1.06*math.cos(2*math.pi*j/28)*.98, (r+w*.95+.004)*math.sin(2*math.pi*j/28)+y*.42, z+.004-.034*math.cos(2*math.pi*j/28)*.5) for j in range(28)], .0062, cut, 6))
    else:
        w = u(.018, .023); zs = (H*.24, H*.76); x = -X/2; r = []
        for z in zs: stick((-X/2-.08, .026, z), (X/2+.08, .026, z+u(-.015, .015)), w, w*.85, bark, .003, 9, 18)
        while x <= X/2+.01:
            q = u(.024, .036); h = H+u(-.09, .10); o = m.plank('pale', (q*2, q*.62, h), wood, cut, (0, 0, 0), s(), worn=.25, cuts=(1, 1, 16), rough=.003); y = .026-w*.86-q*.31+.004
            for v in o.data.vertices:                             # hewn to a point
                t = max(0, (v.co.z-h/2+q*1.7)/(q*1.7)); v.co.x *= 1-.80*t
            p.place(o, (0, 0, 0), (u(-1, 1)*.4, u(-1.6, 1.6), 0)); B.append(p.place(o, (x, y, h/2)))
            for z in zs: B.append(p.lathe('peg', [(.0055, -.004), (.006, .004), (0, .0045)], cut, (x+u(-.006, .006), y-q*.31-.001, z), (90, 0, 0), steps=8))
            x += q*2+u(.018, .055)
    return p.join(B, 'x'), dict(kind=kind, grey=grey)
