"""Plain stones: a standing stone, a boulder, a flat stepping stone, a small pile. Foot at z 0. make(seed) -> one object."""
import math, random, bmesh
import parts as p, more as m
from mathutils import Vector

def make(seed):
    R = random.Random(seed*5449+17); u = R.uniform; kind = ('standing', 'boulder', 'step', 'pile')[seed % 4]; B = []; top = 'none'
    tone, c = R.choice((('stone_lime', (.46, .42, .35)), ('stone_grey', (.27, .265, .25)), ('stone_lava', (.09, .08, .078)))); st = p.material(tone, c, .9); moss = p.material('moss', (.06, .10, .025), .95)
    def flat_foot(o, share):
        """sinks a stone by a share of its height and cuts it flat at the ground"""
        z = [v.co.z for v in o.data.vertices]; g = min(z)+(max(z)-min(z))*share
        for v in o.data.vertices: v.co.z = max(0, v.co.z-g)
        return o
    if kind == 'standing':
        W = u(.26, .46); H = u(.65, 1.25); t = W*u(.38, .60); top = R.choice(('round', 'flat', 'peak')); lean = u(-.05, .05); bm = bmesh.new(); N = 14
        for i in range(N+1):
            f = i/N; z = H*f; e = max(0, (f-.72)/.28); w = W/2*(1-.16*f)*({'round': max(.12, 1-e**3.2)**.6, 'flat': 1-.12*e, 'peak': 1-.80*e}[top])*(1+.10*m.n1(f*3, seed)); d = t/2*(1-.22*f)*(1-.25*e)
            for k in range(12): a = 2*math.pi*k/12; x, y = math.cos(a), math.sin(a); q = (abs(x)**3+abs(y)**3)**(-1/3); bm.verts.new((x*q*w+lean*z, y*q*d, z))
        bm.verts.ensure_lookup_table(); V = bm.verts
        for i in range(N):
            for k in range(12): j = (k+1) % 12; bm.faces.new((V[i*12+k], V[i*12+j], V[i*12+12+j], V[i*12+12+k]))
        bm.faces.new([V[k] for k in range(12)][::-1]); bm.faces.new([V[N*12+k] for k in range(12)]); o = m.weather(m.even(p.obj(bm, 'stone', st), H/70), seed, W*1.6, .8); B.append(flat_foot(o, .02))
        if u(0, 1) < .6: B.append(m.mossy(W*.85, u(.035, .06), moss, R, seed))
    elif kind == 'boulder':
        s = u(.35, .85); B.append(flat_foot(m.rock((s*u(.95, 1.3), s*u(.8, 1.0), s*u(.62, .85)), st, R, seed, voxel=s/42), .12))
        if u(0, 1) < .5: B.append(p.place(m.mossy(s*.42, u(.03, .05), moss, R, seed), (s*u(.2, .35), -s*.38, 0)))
    elif kind == 'step': s = u(.42, .75); B.append(flat_foot(m.rock((s*u(1, 1.35), s, u(.11, .18)), st, R, seed, cuts=9, voxel=s/48, rough=.55), .15))
    else:
        s = u(.22, .34); n = R.randint(5, 8)
        for i in range(n):
            a = 2*math.pi*i/n+u(-.2, .2); q = s*n*.155; k = s*u(.75, 1.1); B.append(p.place(flat_foot(m.rock((k*1.15, k*.95, k*.8), st, R, seed*31+i, voxel=k/22), .08), (q*math.cos(a), q*math.sin(a), 0), (0, 0, u(0, 360))))
        B.append(p.place(flat_foot(m.rock((s*n*.27, s*n*.27, s*.95), st, R, seed*31+20, voxel=s/18), .05), (0, 0, 0)))
        for i in range(max(2, n-4)): a = 2*math.pi*i/max(2, n-4)+u(-.3, .3); k = s*u(.65, .85); B.append(p.place(m.rock((k*1.15, k, k*.62), st, R, seed*31+40+i, voxel=k/20), (s*.45*math.cos(a), s*.45*math.sin(a), s*.95), (u(-12, 12), u(-12, 12), u(0, 360))))
    return p.join(B, 'x'), dict(kind=kind, top=top, tone=tone)
