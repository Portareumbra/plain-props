"""Plain standing stones: round, flat or pointed at the top, some with moss at the foot. Foot at z 0. make(seed) -> one object."""
import math, random, bmesh
import parts as p, more as m
from mathutils import Vector

def make(seed):
    R = random.Random(seed*5449+17); u = R.uniform; k0 = [seed*47]; B = []
    def s(): k0[0] += 1; return k0[0]
    tone, c = R.choice((('stone_lime', (.46, .42, .35)), ('stone_grey', (.27, .265, .25)), ('stone_lava', (.09, .08, .078)))); st = p.material(tone, c, .9)
    def rough(o, much, f=1.0):
        for v in o.data.vertices: q = v.co.copy(); v.co += Vector((m.n3(q*4*f, seed), m.n3(q*4*f, seed+1), m.n3(q*4*f, seed+2)))*much+Vector((m.n3(q*22*f, seed+3), m.n3(q*22*f, seed+4), m.n3(q*22*f, seed+5)))*much*.28
        return o
    def slab(out, t, mat=st):
        """flat stone from an outline (x, z), thickness t along Y with rounded edges"""
        S = len(out); C = Vector((0, 0, sum(z for x, z in out)/S)); bm = bmesh.new(); prof = [(.0, -.5), (.965, -.5), (1, -.36), (1.006, 0), (1, .36), (.965, .5), (.0, .5)]
        K = 7
        def pt(k, f, y): x, z = out[k]; d = Vector((x-C.x, 0, z-C.z)); w = d*f; return bm.verts.new((C.x+w.x, y*t, C.z+w.z))
        F = [[pt(k, f, -.5) for k in range(S)] for f in [i/K*.965 for i in range(1, K+1)]]; E = [[pt(k, q, y) for k in range(S)] for q, y in prof[2:5]]; G = [[pt(k, f, .5) for k in range(S)] for f in [i/K*.965 for i in range(K, 0, -1)]]; A = F+E+G
        for a, b in zip(A, A[1:]):
            for k in range(S): bm.faces.new((a[k], a[(k+1) % S], b[(k+1) % S], b[k]))
        for a, y in ((A[0], -.5), (A[-1], .5)):
            v = bm.verts.new((C.x, y*t, C.z))
            for k in range(S): bm.faces.new((a[k], a[(k+1) % S], v))
        return p.obj(bm, 'stone', mat)
    W = u(.24, .42); H = u(.65, 1.25); t = u(.10, .17); N = 26; top = R.choice(('round', 'flat', 'peak')); out = []
    def xw(z): return W/2*(1-.10*z/H)
    zt = H*(.80 if top != 'flat' else .97)
    for k in range(N): out.append((-xw(0)+2*xw(0)*k/N, 0))
    for k in range(N): z = zt*k/N; out.append((xw(z), z))
    for k in range(N): a = k/N; x = xw(zt)*(1-2*a); out.append((x, zt+((H-zt)*math.sin(math.pi*a)**.7 if top == 'round' else (H-zt)*(1-abs(1-2*a)) if top == 'peak' else 0)))
    for k in range(N): z = zt*(1-k/N); out.append((-xw(z), z))
    o = slab(out, t); rough(o, .016)
    B.append(o)
    if u(0, 1) < .6: h = u(.03, .06); o = p.lathe('foot', [(W*.80, 0), (W*.72, h), (W*.35, h*1.8), (0, h*2)], p.material('moss', (.06, .10, .025), .95), steps=48, wobble=.02, seed=s()); [setattr(v.co, 'z', max(0, v.co.z)) for v in o.data.vertices]; B.append(o)
    return p.join(B, 'x'), dict(top=top, tone=tone)
