"""Firewood: split logs stacked between stakes, a loose heap, a bundle of branches bound with withies, a chopping block with split pieces. Foot at z 0. make(seed) -> one object."""
import math, random, bmesh
import parts as p, more as m
from mathutils import Vector, Matrix

def make(seed):
    R = random.Random(seed*7919+5); u = R.uniform; kind = ('stack', 'bundle', 'heap', 'block')[seed % 4]; grey = u(0, 1) < .4; k0 = [seed*61]; B = []
    def s(): k0[0] += 1; return k0[0]
    b0 = R.choice(((.115, .085, .06), (.16, .135, .11), (.20, .17, .135))); bark = p.material('bark', b0, .95); cut = p.material('wood_cut_old' if grey else 'wood_cut', (.33, .29, .235) if grey else (.47, .32, .18), .85)
    def log(L, r, part, seed):
        """part 1 = round, 2 = halved, 4 = quartered; bark outside, cut wood on the split faces and the ends; lies along X"""
        w = 2*math.pi/part; n = {1: 18, 2: 11, 4: 7}[part]; A = [(r*math.cos(w*k/n+(.0 if part == 1 else (math.pi-w)/2)), r*math.sin(w*k/n+(0 if part == 1 else (math.pi-w)/2))) for k in range(n if part == 1 else n+1)]
        if part > 1:
            a, b = Vector((*A[-1], 0)), Vector((*A[0], 0)); mid = Vector((0, 0, 0)); A += [tuple((a.lerp(mid, t))[:2]) for t in ((.33, .66, 1) if part == 4 else (.25, .5, .75))]
            if part == 4: A += [tuple((mid.lerp(b, t))[:2]) for t in (.33, .66)]
            else: A += []
            cy = sum(y for x, y in A)/len(A); A = [(x, y-cy) for x, y in A]
        N = 10; bm = bmesh.new(); rows = []; M = len(A); nb = n if part > 1 else M; bw = u(-.012, .012)
        for i in range(N+1):
            x = -L/2+L*i/N; k = 1+.05*m.n1(i*.5, seed); e = .985 if i in (0, N) else 1; g = bw*math.sin(math.pi*i/N); rows.append([bm.verts.new((x+(.004*m.n1(j*.9, seed+i) if i in (0, N) else 0), a*k*e*(1+.05*m.n1(j*.8+i*.25, seed+2))+g, b*k*e*(1+.05*m.n1(j*.8+i*.25+9, seed+2)))) for j, (a, b) in enumerate(A)])
        for a, b in zip(rows, rows[1:]):
            for j in range(M): f = bm.faces.new((a[j], a[(j+1) % M], b[(j+1) % M], b[j])); f.material_index = 0 if j < nb else 1
        for q in (rows[0][::-1], rows[-1]): f = bm.faces.new(q); f.material_index = 1
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4]); o = p.obj(bm, 'log', bark); o.data.materials.append(cut); return o
    if kind == 'stack' or kind == 'heap':
        L = u(.32, .5); r = u(.05, .075); W = u(.8, 1.7) if kind == 'stack' else u(.9, 1.4); rows = R.randint(5, 9) if kind == 'stack' else R.randint(4, 6); z = r*.8; d = r*1.62
        for i in range(rows):
            n = int(W/d)-(0 if kind == 'stack' else i*max(1, int(W/d)//rows)); 
            if n < 1: break
            for j in range(n):
                part = R.choice((1, 2, 2, 4, 4)); rr = r*(1 if part == 1 else 1.18 if part == 2 else 1.5)*u(.9, 1.06); o = log(L*u(.92, 1.06), rr, part, s()); y = (j-(n-1)/2)*d+(d/2 if i % 2 and kind == 'stack' else 0)*.6
                p.place(o, (0, 0, 0), (R.choice((0, 90, 180, 270))+u(-22, 22), 0, 0)); B.append(p.place(o, (u(-.02, .02), y+u(-.006, .006), z+u(-.005, .005)), (0, u(-1.5, 1.5) if kind == 'stack' else u(-5, 5), u(-2, 2) if kind == 'stack' else u(-9, 9))))
            z += d*.82
        if kind == 'stack':
            for a in (-1, 1):
                for x in (-L*.3, L*.3): P = [Vector((x+.01*m.n1(k*.5, seed+a), a*(W/2+r*.35+.02*k/8), z*1.12*k/8)) for k in range(9)]; B.append(p.tube('stake', P, [.021*(1.1-.2*k/8) for k in range(9)], bark, steps=10, wobble=.0015, seed=s()))
    elif kind == 'bundle':
        L = u(.7, 1.15); K = u(.11, .17); n = int(56*(K/.13)**2); g = 2.399963; tie = p.material('withy', (.24, .15, .07), .85)
        for i in range(n):
            q = math.sqrt((i+.5)/n)*K; a = i*g; r = u(.008, .016); l = L*u(.8, 1.08); N = 9; h = u(-.05, .05)
            def f(k): x = l*(k/N-.5)+h; w = 1+.55*(2*x/L)**2; return Vector((x, q*w*math.cos(a)+.012*m.n1(k*.5, seed+i), K+q*w*math.sin(a)*.95+.012*m.n1(k*.5+7, seed+i)))
            B.append(p.tube('twig', [f(k) for k in range(N+1)], [r*(1.15-.5*k/N) for k in range(N+1)] if i % 2 else [r*(.65+.5*k/N) for k in range(N+1)], bark if i % 5 else cut, steps=7, wobble=.0012, seed=s()))
        for x in (-L*.2, L*.2):
            for j in range(2): B.append(m.ring('tie', [Vector((x+.013*j+.004*math.sin(2*t), (K*1.10+.009)*math.cos(t), K+(K*1.05+.009)*math.sin(t))) for t in [2*math.pi*k/36 for k in range(36)]], .0065, tie, sides=8))
        lo = min(v.co.z for o in B for v in o.data.vertices)
        for o in B: p.place(o, (0, 0, -lo))
    else:
        H = u(.34, .5); r = u(.17, .25); L = [(r*1.10, 0), (r*1.04, .03), (r, .09), (r*.99, H*.5), (r*1.0, H-.02), (r*.975, H-.004)]; o = p.lathe('block', L+[(r*.7, H-.002), (r*.35, H-.005), (0, H-.006)], bark, steps=56, wobble=.012, seed=s()); o.data.materials.append(cut)
        for f in o.data.polygons: f.material_index = 1 if f.normal.z > .8 else 0
        B.append(o); l = u(.20, .26); o = log(l, u(.075, .10), R.choice((1, 2)), s()); p.place(o, (0, 0, 0), (0, 90, 0)); B.append(p.place(o, (r*.2, r*.1, H-.012+l/2), (0, 0, u(0, 360))))
        for i in range(R.randint(4, 9)):
            a = u(0, 2*math.pi); q = r+u(.16, .42); part = R.choice((2, 4, 4)); o = log(u(.28, .38), .06*(1 if part == 2 else 1.25), part, s()); p.place(o, (0, 0, 0), (R.choice((0, 180, 135)), 0, u(0, 360))); d = Vector((math.cos(a), math.sin(a), 0)); lo = min(v.co.z for v in o.data.vertices); q = r*.98-min(v.co.dot(d) for v in o.data.vertices); B.append(p.place(o, (q*d.x, q*d.y, -lo)))      # lies against the block
    return p.join(B, 'x'), dict(kind=kind, grey=grey)
