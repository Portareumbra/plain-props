"""Beehives: lying clay tubes on a stone bench, a coiled straw skep, a hollow log with a lid. Foot at z 0. make(seed) -> one object."""
import math, random
import parts as p, more as m
from mathutils import Vector

def make(seed):
    R = random.Random(seed*9049+11); u = R.uniform; kind = ('clay', 'straw', 'log')[seed % 3]; k0 = [seed*83]; B = []
    def s(): k0[0] += 1; return k0[0]
    hole = p.material('dark', (.015, .012, .010), .95); wood = p.material('wood_old', (.26, .225, .185), .84); stone = p.material('stone', (.40, .37, .32), .9)
    def slab(x, y, z0, h, at=(0, 0)): B.append(p.board('stone', (x, y, h), stone, (at[0], at[1], z0+h/2), (0, 0, u(-2, 2)), round_edge=min(h, .05)*.3, cuts=7, wobble=.010, seed=s()))
    if kind == 'clay':
        c = R.choice(((.44, .21, .11), (.50, .33, .20))); clay = p.material('clay', c, .85); r = u(.15, .19); L = u(.52, .68); n = R.randint(2, 4); d = r*2.12; bh = u(.18, .30); W = n*d+.12
        for a in (-1, 1): slab(.24, L*.72, 0, bh, (a*(W/2-.16), 0))
        slab(W, L*.82, bh-.012, .075); z = bh+.063
        for row in range(R.choice((1, 2))):
            for i in range(n-row):
                rr = r*u(.95, 1.03); l = L*u(.95, 1.04); line = m.smooth([(rr*.70, 0), (rr*.92, l*.06), (rr*.97, l*.3), (rr, l*.7), (rr*1.02, l*.96), (rr*1.07, l*.98), (rr*1.07, l)], 7); o = m.pot('tube', line, .014, clay, steps=64, ridge=.0012, oval=.012, seed=s(), floor=.02, chips=R.randint(0, 2)); lid = p.lathe('lid', [(rr*.985, l-.045), (rr*.985, l-.022), (rr*.6, l-.018), (0, l-.017)], clay if u(0, 1) < .6 else wood, steps=48, wobble=.002, seed=s()); g = p.lathe('hole', [(rr*.13, l-.021), (rr*.135, l-.0145), (0, l-.0145)], hole, steps=16, seed=s())
                for q in (o, lid, g): p.place(q, (0, -rr*.72, 0) if q is g else (0, 0, 0)); p.place(q, (0, 0, 0), (90, 0, 0)); B.append(p.place(q, ((i-(n-row-1)/2)*d, l/2, z+rr*.985)))
            z += d*.875
        if u(0, 1) < .6:
            for i in range(R.randint(2, 4)): h = u(.05, .08); a = u(-.35, .35)*W; B.append(p.board('stone', (u(.10, .18), u(.10, .16), h), stone, (a, u(-.1, .1), bh+.063+h/2-.006), (0, 0, u(0, 90)), round_edge=.02, cuts=4, wobble=.012, seed=s()))
    elif kind == 'straw':
        straw = p.material('straw', (.50, .36, .15), .9); bind = p.material('withy', (.24, .15, .07), .85); r = u(.17, .23); H = u(.32, .42); e = u(.011, .014); n = int(H/(e*1.72)); zt = u(.10, .22)
        slab(r*2.6, r*2.5, zt, .055)
        for a in (-1, 1): slab(.13, r*2.0, 0, zt+.012, (a*r*.8, 0))
        z0 = zt+.055+e*.8; T = n*46; P = []
        for k in range(T+1):
            f = k/46/n; rad = r*(1-max(0, (f-.30)/.70)**2.3)**.5 if f < 1 else 0; P.append(Vector(((rad*.985+e*.4)*math.cos(2*math.pi*k/46), (rad*.985+e*.4)*math.sin(2*math.pi*k/46), z0+H*(f if f < .3 else .3+.7*math.sin((f-.3)/.7*math.pi/2)*.78+.22*.7*0))))
        B.append(p.tube('coil', P, [e*(1+.05*math.sin(k*1.9)) for k in range(T+1)], straw, steps=8, wobble=.0016, seed=s())); inner = [(max(0, math.hypot(P[k].x, P[k].y)-e*.5), P[k].z) for k in range(0, T+1, 23)]; B.append(p.lathe('inner', [(inner[0][0], z0-e*.6)]+inner[:-1]+[(0, inner[-1][1])], straw, steps=40, seed=s()))
        for j in range(16):
            a = 2*math.pi*j/16; Q = []
            for k in range(0, T-46, 46): i = min(T, k+int(46*j/16)); w = P[i]; d = Vector((w.x, w.y, 0)); d = d.normalized() if d.length > .01 else Vector((0, 0, 1)); Q.append(w+d*e*1.02+Vector((0, 0, e*.2)))
            if len(Q) > 3: B.append(p.tube('stitch', Q, e*.20, bind, steps=6, seed=s()))
        o = p.lathe('hole', [(.026, -.012), (.027, .010), (0, .011)], hole, steps=20, seed=s()); p.place(o, (0, 0, 0), (90, 0, 0)); B.append(p.place(o, (0, -r*1.0-e*.9, z0+.035)))
    else:
        bark = p.material('bark', (.15, .11, .075), .95); r = u(.15, .21); H = u(.55, .85); zt = u(.05, .09); slab(r*2.5, r*2.4, 0, zt); L = [(r*1.03, zt-.01), (r, zt+.04), (r*.97, zt+H*.5), (r*.985, zt+H-.02), (r*.96, zt+H)]; o = p.lathe('log', m.smooth(L, 9), bark, steps=72, wobble=.010, seed=s())
        for v in o.data.vertices: a = math.atan2(v.co.y, v.co.x); f = 1+.022*math.sin(17*a+3*m.n1(v.co.z*4, seed))+.018*m.n1(a*5+v.co.z, seed); v.co.x *= f; v.co.y *= f
        B.append(o); B.append(p.lathe('lid', [(r*1.16, zt+H-.006), (r*1.19, zt+H+.012), (r*1.15, zt+H+.034), (r*.6, zt+H+.040), (0, zt+H+.041)], wood, steps=48, wobble=.007, seed=s())); h = u(.06, .10); B.append(p.board('stone', (r*1.0, r*.8, h), stone, (u(-.02, .02), 0, zt+H+.036+h/2-.004), (0, 0, u(0, 90)), round_edge=.03, cuts=5, wobble=.014, seed=s()))
        for k in range(R.randint(1, 3)): o = p.lathe('hole', [(.013, -.03), (.0135, .012), (0, .013)], hole, steps=14, seed=s()); p.place(o, (0, 0, 0), (90, 0, 0)); B.append(p.place(o, (u(-.03, .03), -r*.985, zt+H*(.28+.17*k))))
        for z in (zt+H*.12, zt+H*.90): B.append(m.ring('band', [Vector(((r*1.035)*math.cos(f), (r*1.035)*math.sin(f), z+.004*math.sin(3*f))) for f in [2*math.pi*q/60 for q in range(60)]], .011, p.material('withy', (.24, .15, .07), .85), sides=8, flat=.8))
    return p.join(B, 'x'), dict(kind=kind)
