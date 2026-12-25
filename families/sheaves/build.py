"""Harvest: a standing sheaf of barley, a stook of sheaves leaned together, a lying sheaf. Foot at z 0. make(seed) -> one object."""
import math, random
import parts as p, more as m
from mathutils import Vector, Matrix

def make(seed):
    R = random.Random(seed*6701+13); u = R.uniform; kind = ('sheaf', 'stook', 'lying')[seed % 3]; k0 = [seed*97]; B = []; g = 2.399963
    def s(): k0[0] += 1; return k0[0]
    ripe = u(0, 1) < .7; c = (.50, .35, .13) if ripe else (.40, .36, .15); straw = p.material('straw', c, .88); ear = p.material('ear', tuple(x*.86 for x in c), .9); tie = p.material('straw_band', tuple(x*.72 for x in c), .9)
    def sheaf(M, H, r, n):
        zt = H*.42; O = [p.lathe('core', [(r*.92, .01), (r*.74, zt*.6), (r*.54, zt), (r*.46, H*.55), (r*.36, H*.66), (0, H*.72)], straw, steps=28, wobble=.012, seed=s())]
        for i in range(n):
            q = math.sqrt((i+.5)/n); q = .30+.70*q; a = i*g; h = H*u(.90, 1.06); N = 7; P = []
            for k in range(N+1):
                f = k/N; z = h*f; w = r*q*(1.12-.62*min(1, z/zt)**1.2 if z < zt else .50+.75*((z-zt)/(h-zt))**1.35); P.append(Vector((w*math.cos(a+.12*f)+.006*m.n1(k+i, seed), w*math.sin(a+.12*f)+.006*m.n1(k+i*2, seed+1), z-(.05*q*max(0, f-.8)*5*H))))
            O.append(p.tube('stalk', P, [.0036]*(N+1), straw, steps=4)); d = (P[-1]-P[-2]).normalized(); e = P[-1]; l = u(.055, .085); O.append(p.tube('ear', [e-d*.012, e+d*l*.15, e+d*l*.5+Vector((0, 0, -.004)), e+d*l*.85+Vector((0, 0, -.012)), e+d*l+Vector((0, 0, -.018))], [.0025, .0068, .0074, .0052, .0014], ear, steps=6, flat=.7))
        for j in range(2): O.append(m.ring('band', [Vector(((r*.60+.004)*math.cos(t), (r*.60+.004)*math.sin(t), zt-.010+j*.020+.004*math.sin(2*t+j))) for t in [2*math.pi*k/40 for k in range(40)]], .012, tie, sides=8))
        for o in O: o.data.transform(M)
        B.extend(O)
    H = u(.85, 1.15); r = u(.13, .18)
    if kind == 'sheaf': sheaf(Matrix.Identity(4), H, r, R.randint(250, 320))
    elif kind == 'lying': sheaf(Matrix.Translation((0, -H/2, r*.93)) @ Matrix.Rotation(math.radians(-90), 4, 'X'), H, r, R.randint(250, 320))
    else:
        n = R.randint(4, 6); d = r*1.9
        for i in range(n): a = 2*math.pi*i/n+u(-.1, .1); t = math.radians(u(12, 16)); sheaf(Matrix.Translation((d*1.25*math.cos(a), d*1.25*math.sin(a), 0)) @ Matrix.Rotation(a, 4, 'Z') @ Matrix.Rotation(-t, 4, 'Y'), H*u(.95, 1.05), r, 150)
    if kind == 'lying':
        for o in B:
            for v in o.data.vertices: v.co.z = max(v.co.z, .002+.02*abs(math.sin(v.co.x*90+v.co.y*40))*0) if v.co.z < .002 else v.co.z
    return p.join(B, 'x'), dict(kind=kind, ripe=ripe)
