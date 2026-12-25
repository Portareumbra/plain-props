"""Mushrooms: a cluster of capped ones out of moss, shelves on a piece of bark. Foot at z 0. make(seed) -> one object."""
import math, random, bmesh
import parts as p, more as m
from mathutils import Vector, Matrix

def make(seed):
    R = random.Random(seed*8117+3); u = R.uniform; kind = ('caps', 'shelves')[seed % 2]; k0 = [seed*71]; B = []
    def s(): k0[0] += 1; return k0[0]
    tone, c = R.choice((('cap_brown', (.24, .115, .05)), ('cap_red', (.36, .045, .03)), ('cap_pale', (.52, .43, .30)))); cap = p.material(tone, c, .45); stem = p.material('stem', (.60, .52, .40), .8); gill = p.material('gill', (.42, .33, .23), .9); moss = p.material('moss', (.06, .10, .025), .95)
    def one(at, r, h, lean, open_):
        """a cap with folded gills under it on a bent stem"""
        cm = cap; S = 56; a0 = u(0, 6.28); d = Vector((math.cos(a0)*lean, math.sin(a0)*lean, 0)); n = 10; rs = r*u(.16, .24); P = [Vector(at)+Vector((0, 0, h*k/n))+d*h*(k/n)**2 for k in range(n+1)]
        B.append(p.tube('stem', P, [rs*(1.45-.55*min(1, k/n*1.6)) for k in range(n+1)], stem, steps=14, wobble=r*.02, seed=s())); top = P[-1]; q = (P[-1]-P[-3]).normalized().to_track_quat('Z', 'Y').to_matrix().to_4x4()
        H = r*(u(.75, 1.0) if open_ < .4 else u(.38, .6)); line = [(rs*.6, -r*.02, 1), (r*.45, -r*.05-H*.05, 1), (r*.80, -r*.10*(1-open_)-H*.10, 1), (r*.95, -r*.16*(1-open_)-H*.10, 1), (r, -r*.12*(1-open_)-H*.03, 0), (r*.97, H*.12, 0), (r*.85, H*.42, 0), (r*.62, H*.70, 0), (r*.32, H*.90, 0), (0, H*(.95 if open_ < .75 else .86), 0)]
        L = []
        for (a, b) in zip(line, line[1:]):
            for k in range(3): t = k/3; L.append((a[0]+(b[0]-a[0])*t, a[1]+(b[1]-a[1])*t, a[2]))
        L.append(line[-1]); bm = bmesh.new(); rows = []; w = u(0, 6)
        for i, (x, z, g) in enumerate(L):
            if x < 1e-6: rows.append([bm.verts.new((0, 0, z))]); continue
            rows.append([bm.verts.new((x*(1+.04*math.sin(3*t+w)+.03*math.sin(5*t+w*2))*math.cos(t), x*(1+.04*math.sin(3*t+w)+.03*math.sin(5*t+w*2))*math.sin(t), z+(r*.055*(-1)**k*min(1, (x/r)*1.4)*(1 if 2 < i < 9 else .3) if g else 0)+r*.03*math.sin(2*t+w))) for k, t in enumerate([2*math.pi*k/S for k in range(S)])])
        for i, (a, b) in enumerate(zip(rows, rows[1:])):
            for k in range(S):
                j = (k+1) % S; f = bm.faces.new((a[k], a[j], b[0])) if len(b) == 1 else bm.faces.new((a[k], a[j], b[j], b[k])); f.material_index = 1 if L[i][2] else 0
        bm.faces.new(rows[0][::-1]).material_index = 1; bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4]); o = p.obj(bm, 'cap', cm); o.data.materials.append(gill); o.data.transform(Matrix.Translation(top) @ q); B.append(o)
        if tone == 'cap_red':                        # white scales left of the veil
            wm = p.material('stem', (.60, .52, .40), .8)
            for k in range(int(u(9, 18))):
                t = u(0, 6.28); e = u(.12, .82); x = r*e; z = H*.95*math.sqrt(max(0, 1-(e*.98)**2)); g = r*u(.035, .075); o = p.lathe('scale', [(g, -g*.5), (g*.9, g*.25), (0, g*.45)], wm, steps=8, wobble=g*.3, seed=s()); o.data.transform(Matrix.Translation(top) @ q @ Matrix.Translation((x*math.cos(t), x*math.sin(t), z-g*.12)) @ Vector((x*math.cos(t), x*math.sin(t), max(.15*r, z))).to_track_quat('Z', 'Y').to_matrix().to_4x4()); B.append(o)
    if kind == 'shelves':
        W = u(.22, .38); H = u(.35, .75); bark = p.material('bark', (.13, .095, .065), .95); bm = bmesh.new(); N, M = 40, 26; g = [[None]*(M+1) for _ in range(N+1)]; bk = [[None]*(M+1) for _ in range(N+1)]; rr = W*.75
        def skin(a, z): return rr*(1+.05*math.sin(a*13+2*m.n1(z*5, seed))+.05*m.n3(Vector((a*3, z*4, 0)), seed))
        A = lambda j: -math.pi*.5+(j/M-.5)*1.5
        for i in range(N+1):
            for j in range(M+1): z = H*i/N; q = skin(A(j), z); e = .02*m.n1(j*.9, seed+(0 if i < N/2 else 5)) if i in (0, N) else 0; g[i][j] = bm.verts.new((q*math.cos(A(j)), q*math.sin(A(j))+rr*.72, z+(abs(e) if i == 0 else e))); bk[i][j] = bm.verts.new(((q-.035)*math.cos(A(j)), (q-.035)*math.sin(A(j))+rr*.72, z+(abs(e) if i == 0 else e)))
        for i in range(N):
            for j in range(M): bm.faces.new((g[i][j], g[i][j+1], g[i+1][j+1], g[i+1][j])); bm.faces.new((bk[i][j], bk[i+1][j], bk[i+1][j+1], bk[i][j+1]))
        for i in range(N): bm.faces.new((g[i][0], g[i+1][0], bk[i+1][0], bk[i][0])); bm.faces.new((g[i][M], bk[i][M], bk[i+1][M], g[i+1][M]))
        for j in range(M): bm.faces.new((g[0][j], bk[0][j], bk[0][j+1], g[0][j+1])); bm.faces.new((g[N][j], g[N][j+1], bk[N][j+1], bk[N][j]))
        B.append(p.obj(bm, 'bark', bark)); z = H*.12
        while z < H*.9:
            a = -math.pi/2+u(-.5, .5); r = W*u(.22, .42)*(1.1-.5*z/H); q = skin(a, z); C = Vector((q*math.cos(a), q*math.sin(a)+rr*.72, z)); S = 40; bm = bmesh.new(); t = r*u(.16, .26); rows = []; w = u(0, 6)
            for x, h, _ in [(.02, -.9, 1), (.45, -.75, 1), (.8, -.45, 1), (.96, -.18, 1), (1, 0, 0), (.95, .16, 0), (.78, .28, 0), (.55, .36, 0), (.3, .46, 0)]: rows.append([bm.verts.new((r*x*(1+.05*math.sin(6*f+w)+.03*math.sin(11*f))*math.cos(f)*1.15, r*x*(1+.05*math.sin(6*f+w))*math.sin(f), t*h*1.6+t*.12*math.sin(4*f+w)*x)) for f in [2*math.pi*k/S for k in range(S)]])
            for i, (e, f) in enumerate(zip(rows, rows[1:])):
                for k in range(S): bm.faces.new((e[k], e[(k+1) % S], f[(k+1) % S], f[k])).material_index = 1 if i < 4 else 0
            bm.faces.new(rows[0][::-1]).material_index = 1; bm.faces.new(rows[-1]); bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4]); o = p.obj(bm, 'shelf', cap); o.data.materials.append(gill); p.place(o, tuple(C+Vector((math.cos(a), math.sin(a), 0))*r*.35), (u(-6, 6), u(-6, 6), math.degrees(a)+90)); B.append(o); z += u(.045, .11)
    else:
        n = R.randint(5, 11); K = u(.09, .17)
        base = p.lathe('moss', [(K*1.25, 0), (K*1.22, .008), (K*1.0, .020), (K*.55, .030), (0, .033)], moss, steps=60, wobble=.012, seed=s())
        for v in base.data.vertices: v.co.z = max(0, v.co.z)
        B.append(base); done = []
        for i in range(n*8):
            if len(done) >= n: break
            a = u(0, 6.28); q = K*math.sqrt(u(.0, 1))*.95; r = u(.018, .052)*(1.25-.5*q/K); h = r*u(1.0, 2.0); x, y = q*math.cos(a), q*math.sin(a)
            if any(math.hypot(x-X, y-Y) < (r+Q)*.62 and abs(h-Z) < (r+Q)*.55 for X, Y, Q, Z in done): continue
            done.append((x, y, r, h)); one((x, y, .008), r, h, u(0, .22), u(0, 1))
    return p.join(B, 'x'), dict(kind=kind, tone=tone)
