"""Ladders: round poles with rungs through them, poles with rungs lashed on, and an old tree trunk with steps cut into it. Upright, foot at z 0. make(seed) -> one object."""
import math, random
import parts as p, more as m
from mathutils import Vector

def make(seed):
    R = random.Random(seed*6151+3); u = R.uniform; kind = ('set_in', 'lashed', 'trunk')[seed % 3]; old = u(0, 1) < .5
    c = (.27, .235, .195) if old else (.26, .16, .085); wood = p.material('wood_old' if old else 'wood', c, .84); bare = p.material('wood_bare', tuple(min(1, x*1.5) for x in c), .8); B = []; k0 = [seed*37]
    def s(): k0[0] += 1; return k0[0]
    H = u(2.2, 4.0) if kind != 'trunk' else u(2.0, 3.2)
    if kind == 'trunk':                                           # one trunk, steps cut from the front
        r = u(.105, .15); n = 24; st = 40; bend = u(-.10, .10); step = u(.27, .33); N = int(H/.0125); import bmesh; bm = bmesh.new(); rows = []
        for i in range(N+1):
            z = H*i/N; rr = r*(1.12-.22*z/H)*(1+.05*m.n1(z*3, seed)); cx = bend*math.sin(math.pi*z/H); q = (z-.22) % step/step; cut = 0
            if .22 < z < H-.12: cut = (1-q)*rr*1.02 if q > .10 else rr*1.02*min(1, q/.10*.9+.1)          # flat tread below, long slope above it
            ring = []
            for k in range(st):
                a = 2*math.pi*k/st; x = rr*math.cos(a)*(1+.035*math.sin(5*a+seed)); y = rr*math.sin(a)*(1+.035*math.sin(4*a+seed)); y = max(y, -rr+cut) if cut else y; ring.append(bm.verts.new((cx+x, y, z+.004*m.n1(a*2+z, seed+3))))
            rows.append(ring)
        for a, b in zip(rows, rows[1:]):
            for k in range(st): bm.faces.new((a[k], a[(k+1) % st], b[(k+1) % st], b[k]))
        bm.faces.new(rows[0][::-1]); bm.faces.new(rows[-1]); B.append(p.obj(bm, 'trunk', wood)); return p.join(B, 'x'), dict(kind=kind, old=old)
    W = u(.36, .46); r = u(.024, .032) if kind == 'set_in' else u(.027, .038); n = 26; lines = []
    for a in (-1, 1):
        w0, w1 = W/2*u(1.0, 1.1), W/2*u(.82, .95); P = [Vector((a*(w0+(w1-w0)*k/n)+.012*m.n1(k*.22, s() if k == 0 else seed+a*9), .014*m.n1(k*.2+5, seed+a*4), H*k/n)) for k in range(n+1)]; lines.append(P)
        B.append(p.tube('pole', P, [r*(1.1-.22*k/n)*(1+.05*m.n1(k*.7, seed+a)) for k in range(n+1)], wood, steps=16, wobble=.0016, seed=s()))
    step = u(.27, .33); zs = []; z = u(.24, .32)
    while z < H-.14: zs.append(z); z += step*u(.96, 1.05)
    def at(P, z): t = z/H*n; i = min(n-1, int(t)); return P[i].lerp(P[i+1], t-i)
    if kind == 'lashed': rope = p.material('rope_hemp', (.36, .27, .16), .92)
    for z in zs:
        a, b = at(lines[0], z+u(-.008, .008)), at(lines[1], z+u(-.008, .008)); d = (b-a).normalized(); q = u(.0135, .0175); over = r+.012 if kind == 'set_in' else u(.06, .11); y = Vector((0, 0 if kind == 'set_in' else -(r+q)*.86, 0)); L = 14
        B.append(p.tube('rung', [a-d*over+y+(b-a+2*d*over)*k/L+Vector((0, 0, .003*m.n1(k*.6, seed+z*7))) for k in range(L+1)], [q*(1+.12*math.sin(math.pi*k/L))*(1 if 0 < k < L else .8) for k in range(L+1)], bare if u(0, 1) < .25 else wood, steps=12, wobble=.0011, seed=s()))
        if kind == 'lashed':                                      # rope wound crosswise round pole and rung
            for c0 in (a, b):
                mid = c0+y*.5; e = .0048
                for t in (-1, 1):
                    for j in range(3):
                        o = (j-1)*e*1.9; Q = []
                        for k in range(26):
                            g = 2*math.pi*k/26; h = Vector((math.cos(g)*t, 0, math.cos(g)))*(max(r, q)*1.30)+Vector((0, math.sin(g)*(r+q+e*1.2), 0)); Q.append(mid+h+Vector((o, 0, -t*o)))
                        B.append(m.ring('lash', Q, e, rope, sides=8))
    return p.join(B, 'x'), dict(kind=kind, old=old, rungs=len(zs))
