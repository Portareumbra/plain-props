"""Buckets: staves held by withy hoops with a rope grip, or a bucket hollowed from one log. Foot at z 0. make(seed) -> one object."""
import math, random, bmesh
import parts as p, more as m
from mathutils import Vector

def make(seed):
    R = random.Random(seed*3253+7); u = R.uniform; kind = ('staves', 'hollow')[seed % 2]; old = u(0, 1) < .5; k0 = [seed*53]; B = []
    def s(): k0[0] += 1; return k0[0]
    c = (.27, .235, .19) if old else R.choice(((.29, .18, .095), (.21, .125, .065))); wood = p.material('wood_old' if old else 'wood', c, .82); bare = p.material('wood_bare', tuple(min(1, x*1.4) for x in c), .8); rope = p.material('rope_hemp', (.36, .27, .16), .92)
    def grip(r, z, y=0):
        P = [Vector((r*math.cos(t), .012*math.sin(3*t)+y, z+r*.95*math.sin(t)*u(.99, 1.01))) for t in [math.pi*k/30 for k in range(31)]]
        for j in range(3): B.append(p.tube('strand', [q+Vector((.0042*math.cos(k*.75+j*2.094)*math.cos(math.pi*k/30), .0042*math.sin(k*.75+j*2.094), .0042*math.cos(k*.75+j*2.094)*math.sin(math.pi*k/30))) for k, q in enumerate(P)], .0046, rope, steps=8, seed=s()))
        for a in (-1, 1): B.append(p.lathe('knot', [(0, -.013), (.010, -.009), (.0135, 0), (.010, .009), (0, .013)], rope, at=(a*r, y, z-.004), steps=14, wobble=.002, seed=s()))
    if kind == 'staves':
        r = u(.115, .165); H = u(.24, .34); flare = u(.03, .16)*R.choice((1, 1, -1)); n = R.randint(12, 17); t = u(.012, .016); ears = (0, n//2)
        def rad(z): return r*(1+flare*z/H)
        W = [u(.8, 1.2) for _ in range(n)]; W[n//2] = W[0]; k = 2*math.pi/sum(W); a0 = -W[0]*k/2
        for i in range(n):
            a1 = a0+W[i]*k; ear = i in ears and abs(math.sin((a0+a1)/2)) < .35; h = H+(.055 if ear else u(-.004, .003)); N = 9; A = 4; bm = bmesh.new(); rows = []; e = .0009/r; q = u(-.0012, .0012)
            for j in range(N+1):
                z = h*j/N; b = rad(min(z, H)); g = [(b+q+.0012*m.n1(j*.6+i*3, seed), a0+e+(a1-a0-2*e)*x/A) for x in range(A+1)]+[(b+q-t, a1-e-(a1-a0-2*e)*x/A) for x in range(A+1)]; rows.append([bm.verts.new((d*math.cos(f), d*math.sin(f), z)) for d, f in g])
            M = len(rows[0])
            for a, b in zip(rows, rows[1:]):
                for x in range(M): bm.faces.new((a[x], a[(x+1) % M], b[(x+1) % M], b[x]))
            bm.faces.new(rows[0][::-1]); bm.faces.new(rows[-1]); bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4]); B.append(p.obj(bm, 'stave', bare if u(0, 1) < .15 else wood)); a0 = a1
        z = .022; d = rad(z)-t*.55; B.append(p.lathe('floor', [(d, z), (d, z+.014), (0, z+.013)], wood, steps=40, wobble=.001, seed=s())); hoop = p.material('withy', (.20, .12, .055), .8)
        for z in (H*.16, H*.80):
            for j in range(2): zz = z+j*.0105; B.append(m.ring('hoop', [Vector(((rad(zz)+.0038)*math.cos(f), (rad(zz)+.0038)*math.sin(f), zz+.0012*math.sin(5*f+j*2))) for f in [2*math.pi*q/60 for q in range(60)]], .0062, hoop, sides=8, flat=.85))
        grip(rad(H)-t*.4, H+.030)
        if u(0, 1) < .55: w = p.material('water', (.03, .045, .04), .05); z = H*u(.55, .82); d = rad(z)-t*.6; B.append(p.lathe('water', [(d, z-.02), (d, z), (0, z)], w, steps=40, seed=s()))
    else:
        r = u(.10, .15); H = u(.22, .34); L = m.smooth([(r*1.05, 0), (r*1.03, H*.1), (r*.97, H*.5), (r*.99, H)], 8); o = m.pot('body', L, u(.016, .022), wood, steps=72, ridge=0, oval=.035, seed=seed, floor=.03, chips=R.randint(0, 2))
        for v in o.data.vertices: a = math.atan2(v.co.y, v.co.x); f = 1+.012*math.sin(9*a+seed)+.008*m.n1(a*4, seed); v.co.x *= f; v.co.y *= f
        B.append(o); z = H*.80; B.append(m.ring('band', [Vector((r*1.035*math.cos(f)*1.03, r*1.035*math.sin(f)*1.03, z)) for f in [2*math.pi*q/60 for q in range(60)]], .0055, rope, sides=8))
        for a in (-1, 1): B.append(p.board('ear', (.030, .046, .11), bare, (a*(r*1.03+.004), 0, H-.005), (0, 0, 0), round_edge=.006))
        grip(r*1.03+.004, H+.045)
    return p.join(B, 'x'), dict(kind=kind, old=old)
