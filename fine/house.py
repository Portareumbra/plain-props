"""house.py : an ancient harbor town house by code. Stone foot, lime plaster over mud brick, flat rimmed roof tiles with cover tiles, board doors and shutters.
python fine/house.py <piece> <out>   piece: house_glb, or house_pic_front|q|back|roof|door|plaster|open.   python fine/house.py dry  : geometry only, numpy.
Metres; x along the front, y to the back, z up. Object name = module_part__material. Door and shutter leaves have their origin on the pivot."""
import sys, os, math, time
import numpy as np
A = np.array; R = np.random.RandomState(5); T0 = time.time()
def log(*a): print(f'[{time.time()-T0:5.0f}s]', *a, flush=True)
def ss(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)
def lin(*c): return (A(c, float)/255.)**2.2
def hsh(i, j, k, s):
    n = (i*374761393 + j*668265263 + k*1274126177 + s*1442695041) & 0xffffffff; n = ((n ^ (n >> 13))*1103515245) & 0xffffffff
    return (n ^ (n >> 16)).astype(np.float64)/4294967295.
def vn(P, f, s):
    q = np.asarray(P, float)*f; i = np.floor(q).astype(np.int64); t = q-i; t = t*t*(3-2*t); o = 0
    for c in range(8):
        d = A([c & 1, (c >> 1) & 1, c >> 2]); w = np.prod(np.where(d, t, 1-t), 1); o = o+w*hsh(i[:, 0]+d[0], i[:, 1]+d[1], i[:, 2]+d[2], s)
    return o
def fb(P, f, s, o=3):
    v = 0; a = 1; n = 0
    for k in range(o): v = v+a*vn(P, f*2.03**k, s+k*17); n += a; a *= .5
    return v/n                                   # 0..1

W, D, EV, SL, TH = 7.10, 5.80, 5.94, .38, .45
WX0, WX1, WY0, WY1, WEV = 7.10, 10.45, .15, 5.65, 3.02
RIDGE = EV+SL*D/2; WRIDGE = WEV+SL*(WY1-WY0)/2; SOC = .44; BAND = .86
# openings: wall, x or y from, to, z from, to, kind
OPEN = [('f', 1.18, 2.36, .36, 2.52, 'door_front'), ('f', 3.31, 4.03, 4.35, 5.17, 'win_fu1'), ('f', 5.17, 5.89, 4.35, 5.17, 'win_fu2'), ('f', 5.16, 5.88, 1.55, 2.37, 'win_fg'),
        ('wf', 7.93, 8.49, 1.52, 2.18, 'win_wing'), ('b', 2.92, 4.08, .36, 2.52, 'door_back'), ('b', 5.24, 5.96, 1.55, 2.37, 'win_bg'), ('b', 3.12, 3.86, 4.35, 5.17, 'win_bu'), ('l', 2.55, 3.25, 4.35, 5.15, 'win_side')]
OB = {}                                          # name -> [list of (V, F, UV, C)], origin
ORG = {}
def add(name, V, F, UV=None, C=None, col=(1, 1, 1), tile=1., org=None):
    V = np.asarray(V, float); F = np.asarray(F, np.int64)
    if not len(F): return
    use = np.zeros(len(V), bool); use[F] = True; m = np.cumsum(use)-1
    V = V[use]; F = m[F]
    if C is None: C = np.tile(A(col, float), (len(V), 1))
    else: C = np.asarray(C)[use]
    if UV is None:                               # box mapping by face direction, per corner
        P = V[F]; n = np.abs(np.cross(P[:, 1]-P[:, 0], P[:, 2]-P[:, 0])+np.cross(P[:, 2]-P[:, 0], P[:, 3]-P[:, 0])) if F.shape[1] == 4 else np.abs(np.cross(P[:, 1]-P[:, 0], P[:, 2]-P[:, 0]))
        k = n.argmax(1); ij = A([[1, 2], [0, 2], [0, 1]])[k]; UV = np.take_along_axis(P, ij[:, None, :].repeat(F.shape[1], 1), 2)/tile
    else: UV = np.asarray(UV)[use][F]
    OB.setdefault(name, []).append((V, F, UV, C))
    if org is not None: ORG[name] = A(org, float)
def quads(nu, nv, flip=False):
    i = np.arange(nu*nv).reshape(nv, nu); F = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    return F[:, ::-1] if flip else F
def lines(br, step):
    br = sorted(set(round(float(b), 4) for b in br)); out = []
    for a, b in zip(br[:-1], br[1:]):
        n = max(1, int(math.ceil((b-a)/(step((a+b)/2) if callable(step) else step)-1e-6))); out += list(a+(b-a)*np.arange(n)/n)
    return A(out+[br[-1]])

# ---------------------------------------------------------------- walls
LIME = lin(233, 224, 211); BLUE = lin(32, 84, 136); MUD = lin(194, 152, 102); SOOT = lin(120, 105, 85)
# mud brick shows: (wall, centre along, centre z, half along, half z)
BARE = [('f', .02, 3.0, .16, 2.9), ('f', .0, 5.3, .34, .5), ('f', 7.08, 3.15, .42, .55), ('f', .65, .88, .22, .10), ('l', 5.78, 5.5, .26, .7), ('l', .02, 2.9, .13, 2.8), ('l', 5.78, 3.0, .16, 2.9),
        ('b', 7.05, 2.9, .40, .75), ('b', 6.55, 2.6, .55, .28), ('b', .04, 3.4, .14, 2.4), ('b', 2.75, .88, .18, .09), ('wf', 10.43, 1.1, .12, .35)]
def bare_f(wall, s, z, P):
    f = np.full(len(s), -1.)
    for w, cs, cz, hs, hz in BARE:
        if w == wall: f = np.maximum(f, 1-np.sqrt(((s-cs)/hs)**2+((z-cz)/hz)**2) + (fb(P, 4.2, 31, 3)-.5)*1.15+(vn(P, 38, 32)-.5)*.16+(vn(P, 17, 33)-.5)*.26+(vn(P, 85, 34)-.5)*.20+(vn(P, 190, 39)-.5)*.09)
    return f
def wallcol(P, wall, s, z, n, top):
    C = np.tile(LIME, (len(P), 1))*(.955+.075*fb(P, 1.3, 2, 4))[:, None]
    C = C*(1-(ss(.52, .78, fb(P, 2.7, 9, 3))*.55)[:, None]*(1-A([.88, .85, .80])))
    C = C*(1-ss(.48, .70, fb(P, .85, 19, 4))[:, None]*(1-A([.87, .855, .835])))       # large soft stains
    C = C*(1+(ss(.56, .74, fb(P, 1.6, 23, 3))*.05)[:, None])
    C = C*(1-crack(P)[:, None]*(1-A([.66, .63, .58])))
    Q = P*A([1, 1, .07]); eave = ss(1.5, .05, top-z); st = ss(.50, .72, fb(Q, 9, 41, 3))*eave*.42       # rain streaks below the eaves
    for w, a, b, z0, z1, k in OPEN:                                                                        # and below the sills
        if w == wall and k.startswith('win'):
            under = ss(z0-1.2, z0-.06, z)*(z < z0-.05); ends = np.exp(-((s-a+.01)/.05)**2)+np.exp(-((s-b-.01)/.05)**2)+.25*ss(a-.05, a+.1, s)*ss(b+.05, b-.1, s)
            st = st+under*ends*.38*(.5+fb(Q, 14, 51, 2))
    C = C*(1-np.clip(st, 0, .6)[:, None]*(1-SOOT/LIME*.9))
    # the painted band: a brushed, wandering upper edge, thin places where the plaster comes through
    H = P*A([.16, .16, 1])                       # noise drawn out along the stroke
    edge = BAND+(fb(P, 2.6, 5, 3)-.5)*.055+(vn(H, 70, 6)-.5)*.030
    mix_ = ss(.012, -.012, z-edge)*(1-.6*ss(.035, 0, edge-z)*ss(.35, .70, vn(H, 120, 7)))
    bl = z < edge+.013
    if bl.any():
        thin = ss(.71, .80, fb(P*A([.8, .8, 1.5]), 6.5, 61, 4))*.45+ss(.80, .93, vn(H, 120, 62))*.05+ss(.52, .42, z+(fb(P, 7, 64)-.5)*.16)*ss(.60, .78, fb(P, 13, 65, 3))*.40
        thin = thin+ss(.80, .90, vn(P, 95, 67))*ss(.52, .70, fb(P, 3, 68, 2))*.40       # small pits through the paint
        B = BLUE*(.80+.40*fb(P, 2.2, 63, 3))[:, None]*(.88+.24*vn(H, 45, 66))[:, None]
        a = (mix_*(1-np.clip(thin, 0, .8)))[bl][:, None]
        C[bl] = C[bl]*(1-a)+B[bl]*a
    foot = ss(1.25, .42, z+.5*(fb(P, 3.0, 71, 3)-.5))*(.55+.4*fb(P, 9, 72, 3))
    return C*(1-foot[:, None]*(1-A([.66, .61, .54])))
def crack(P):
    """0..1, thin wandering lines in a few places"""
    Q = P+np.c_[fb(P, 7, 25), fb(P, 7, 26), fb(P, 7, 27)]*.16
    return ss(.0042, .0008, np.abs(fb(Q*A([1.6, 1.6, .8]), .9, 28, 2)-.5))*ss(.52, .66, fb(P, 1.15, 29, 2))
def brick(P, s, z):
    """mud bricks: relief (m) and colour"""
    row = np.floor(z/.095).astype(np.int64); sh = hsh(row, row*0, row*0, 3)*.4; col = np.floor((s+sh)/.38).astype(np.int64)
    fz = z/.095-row; fs = (s+sh)/.38-col; w = (vn(P, 22, 8)-.5)*.10
    joint = np.maximum(ss(.22, .09, np.minimum(fz, 1-fz)+w), ss(.048, .018, np.minimum(fs, 1-fs)+w*.3)); k = hsh(row, col, row*0, 9)
    rel = -joint*.018+(k-.5)*.008+(fb(P, 30, 81, 3)-.5)*.007
    C = MUD*(.72+.5*k)[:, None]*(.85+.3*fb(P, 12, 82, 3))[:, None]; C = C*(1-joint[:, None]*.65)+lin(206, 188, 156)*joint[:, None]*.65
    return rel, C
def zrows(extra, top):
    br = [0, SOC, BAND, top]+[v for v in extra if 0 < v < top]
    return lines(br, lambda m: .0095 if m < 2.7 else .0135)
def wallface(wall, p0, p1, L0, L1, eave, gable=False, corner=(True, True), zfrom=SOC-.02):
    """one outer wall face from p0 to p1 (xy), along coordinate from L0 to L1 (picture measure)"""
    p0 = A(p0, float); p1 = A(p1, float); L = np.linalg.norm(p1-p0); t = (p1-p0)/L; n = A([t[1], -t[0]])
    sg = (L1-L0)/L; ops = [o for o in OPEN if o[0] == wall]
    br = [0, L, .06, L-.06]+[(v-L0)/sg for o in ops for v in o[1:3]]
    U = lines([b for b in br if 0 <= b <= L], .0105)
    Z = zrows([v for o in ops for v in o[3:5]], eave); Z = Z[Z >= zfrom]
    ng = int((RIDGE if wall in 'lr' else WRIDGE) - eave > 0 and gable and (SL*L/2)/.016) if gable else 0
    u = np.tile(U, (len(Z)+ng, 1)); z = np.repeat(Z[:, None], len(U), 1)
    top = np.full(len(U), eave)
    if gable:
        top = eave+SL*np.minimum(U, L-U); g = eave+(top-eave)[None, :]*(np.arange(1, ng+1)/ng)[:, None]; z = np.vstack([z, g])
    nu, nv = len(U), len(z); u = u.ravel(); z = z.ravel(); s = L0+u*sg; tp = np.tile(top, nv)
    def pos(u, z, d):
        xy = p0+t*u[:, None]+n*d[:, None]; return np.c_[xy, z]
    P = pos(u, z, u*0)
    f = bare_f(wall, s, z, P)
    def ev(u, z, s, tp):
        """plaster surface, brick surface, their colours, and f (>0: the lime is gone) at the points (u, z)"""
        P = pos(u, z, u*0); f = bare_f(wall, s, z, P)
        d = (fb(P, 1.1, 11, 3)-.5)*.022+(fb(P, 7, 12, 3)-.5)*.007+(vn(P, 45, 13)-.5)*.0016-crack(P)*.0022
        rel, MC = brick(P, u, z); r = .035
        cut = u*0
        for end, on in ((u, corner[0]), (L-u, corner[1])):
            if on: q = np.clip(r-end, 0, r); cut = cut+(r-np.sqrt(r*r-q*q*.96))
        lip = ss(-.35, 0, f)*.004                  # the plaster swells a little before it breaks
        deep = ss(.06, .12, f+(vn(P, 11, 35)-.5)*.55+(vn(P, 47, 36)-.5)*.14)[:, None]     # 0 the old under coat, 1 the bare brick
        coat = LIME*A([.76, .64, .47])*(.80+.36*fb(P, 60, 37, 3))[:, None]
        dm = d-cut+(-.016+(fb(P, 55, 38, 3)-.5)*.007)*(1-deep[:, 0])+(-.034+rel)*deep[:, 0]
        return pos(u, z, d+lip-cut), pos(u, z, dm), wallcol(P, wall, s, z, n, tp), (coat*(1-deep)+MC*deep)*(1-ss(1.4, .1, tp-z)[:, None]*.2), f
    PL, PM, C, MC, f = ev(u, z, s, tp)
    F = quads(nu, nv); cu = u[F].mean(1); cz = z[F].mean(1); cs = L0+cu*sg
    keep = np.ones(len(F), bool)
    for o in ops: keep &= ~((cs > o[1]) & (cs < o[2]) & (cz > o[3]) & (cz < o[4]))
    F = F[keep]; k = (f[F] > 0).sum(1)
    add(f'wall_{wall}__lime', PL, F[k == 0], C=C, tile=1.6)
    add(f'wall_{wall}_brick__mud', PM, F[k == 4], C=MC, tile=.6)
    # the quads the break runs through are cut along it, and the broken rim of the lime closes the step
    mix = F[(k > 0) & (k < 4)]
    if len(mix):
        cut_u = []; cut_z = []; seen = {}; lime = []; mud = []; rim = []
        def point(a, b):
            key = (min(a, b), max(a, b))
            if key not in seen:
                i, j = key; t = f[i]/(f[i]-f[j]); seen[key] = len(u)+len(cut_u); cut_u.append(u[i]+(u[j]-u[i])*t); cut_z.append(z[i]+(z[j]-z[i])*t)
            return seen[key]
        for q in mix.tolist():
            po = []; pi_ = []; edge = []
            for c in range(4):
                a, b = q[c], q[(c+1) % 4]; ia, ib = f[a] > 0, f[b] > 0
                (pi_ if ia else po).append(a)
                if ia != ib: m = point(a, b); po.append(m); pi_.append(m); edge.append((m, ib))
            for poly, out in ((po, lime), (pi_, mud)):
                out += [(poly[0], poly[e], poly[e+1]) for e in range(1, len(poly)-1)]
            m = len(po)
            for e in range(m):                     # boundary edges of the lime part: between two cut points
                a, b = po[e], po[(e+1) % m]
                if a >= len(u) and b >= len(u): rim.append((a, b))
        cu = A(cut_u); cz = A(cut_z); tp2 = np.full(len(cu), eave) if not gable else eave+SL*np.minimum(cu, L-cu)
        L2, M2, C2, MC2, _ = ev(cu, cz, L0+cu*sg, tp2)
        PL2 = np.vstack([PL, L2]); PM2 = np.vstack([PM, M2]); C2 = np.vstack([C, C2]); MC2 = np.vstack([MC, MC2]); N = len(PL2)
        add(f'wall_{wall}_edge__lime', PL2, lime, C=C2, tile=1.6)
        add(f'wall_{wall}_edgebrick__mud', PM2, mud, C=MC2, tile=.6)
        tri = [t for a, b in rim for t in ((b, a, a+N), (b, a+N, b+N))]
        add(f'wall_{wall}_rim__lime', np.vstack([PL2, PM2]), tri, C=np.vstack([C2*.86, C2*A([.66, .58, .48])]), tile=.3)
    crumbs(wall, s, z, f, n, t, pos, ev, u, tp)
def crumbs(wall, s, z, f, n, t, pos, ev, u, tp):
    """small flakes of lime along the broken edge and straw in the mud"""
    rs = np.random.RandomState(sum(map(ord, wall))+41); nn = np.r_[n, 0.]; tt = np.r_[t, 0.]; up = A([0, 0, 1.])
    for kind, mask, count in (('flake', (f > -.05) & (f < .12), .035), ('straw', f > .22, .045)):
        idx = np.nonzero(mask & (z > SOC+.03) & (z < tp-.03))[0]
        if not len(idx): continue
        idx = rs.choice(idx, int(len(idx)*count), replace=False)
        PL, PM, CL, CM, _ = ev(u[idx], z[idx], s[idx], tp[idx]); V = []; F = []; C = []; base = 0
        for i in range(len(idx)):
            ang = rs.uniform(0, math.pi); a = tt*math.cos(ang)+up*math.sin(ang); b = up*math.cos(ang)-tt*math.sin(ang)
            if kind == 'flake':
                on = f[idx[i]] < 0; k = 6; r = rs.uniform(.004, .013)*(1 if rs.rand() > .1 else 1.8); th = rs.uniform(.002, .004)
                c = (PL[i]+nn*.0012) if on else PM[i]+nn*th*.6; col = (CL[i]*A([.80, .76, .69])*rs.uniform(.85, 1.05))
                ring = [c+a*math.cos(q)*r*rs.uniform(.5, 1.25)+b*math.sin(q)*r*rs.uniform(.4, .9) for q in np.arange(k)*2*math.pi/k]
                top = [p+nn*th+(nn*rs.uniform(0, .004)) for p in ring]
            else:
                k = 4; L = rs.uniform(.006, .020); w = rs.uniform(.0006, .0014); c = PM[i]+nn*.0012
                ring = [c-a*L-b*w, c+a*L-b*w, c+a*L+b*w, c-a*L+b*w]
                top = [p+nn*.0018+a*rs.uniform(-.004, .004) for p in ring]; col = lin(206, 170, 108)*rs.uniform(.6, 1.1)
            V += ring+top; C += [col]*(2*k)
            for e in range(k): F.append((base+e, base+(e+1) % k, base+k+(e+1) % k, base+k+e))
            for e in range(1, k-1, 2): F.append((base+k, base+k+e, base+k+e+1, base+k+min(e+2, k-1)))
            base += 2*k
        if not V: continue
        V = A(V); F = A(F)
        m = V[F]; nr = np.cross(m[:, 1]-m[:, 0], m[:, 2]-m[:, 0]); mid = V.reshape(len(idx), -1, 3).mean(1)[F[:, 0]//(2*k)]
        flip = (nr*(m.mean(1)-mid)).sum(1) < 0; F[flip] = F[flip, ::-1]
        add(f'wall_{wall}_{kind}__{"lime" if kind == "flake" else "mud"}', V, F, C=A(C), tile=.3)
def slab(name, o, a, b, c, na, nb, nc, col, tile=1., rough=.006, rad=.012, seed=1, uv_grain=False, org=None, tint=None, wear=None):
    """a rounded, uneven block: corner o, edge vectors a b c, grid counts; returns nothing"""
    o = A(o, float); E = [A(a, float), A(b, float), A(c, float)]; N = [na, nb, nc]; L = [np.linalg.norm(e) for e in E]; e3 = [E[i]/L[i] for i in range(3)]
    Vs = []; Fs = []; base = 0
    for ax in range(3):
        i, j = [k for k in range(3) if k != ax]
        for side in (0, 1):
            def par(n, l): r = min(rad/l, .25); return np.r_[0, r*.35, np.linspace(r, 1-r, max(2, n)), 1-r*.35, 1]
            pu, pv = par(N[i], L[i]), par(N[j], L[j]); U, V = np.meshgrid(pu, pv)
            q = np.zeros((U.size, 3)); q[:, i] = U.ravel()*L[i]; q[:, j] = V.ravel()*L[j]; q[:, ax] = side*L[ax]
            F = quads(len(pu), len(pv))
            if (side == 0) ^ (ax == 1): F = F[:, ::-1]
            Vs.append(q); Fs.append(F+base); base += len(q)
    q = np.vstack(Vs); F = np.vstack(Fs); Ln = A(L); r = min(rad, Ln.min()*.45)
    core = np.clip(q, r, Ln-r); d = q-core; l = np.linalg.norm(d, axis=1, keepdims=True); q = core+d/np.maximum(l, 1e-9)*np.minimum(l, r)
    P = o+q[:, 0:1]*e3[0]+q[:, 1:2]*e3[1]+q[:, 2:3]*e3[2]
    nrm = d/np.maximum(l, 1e-9); Nw = nrm[:, 0:1]*e3[0]+nrm[:, 1:2]*e3[1]+nrm[:, 2:3]*e3[2]
    h = (fb(P, 9, seed, 3)-.5)*2*rough+(fb(P, 40, seed+3, 2)-.5)*rough*.35-ss(.66, .80, fb(P, 17, seed+7, 3))*rough*1.3
    if np.linalg.det(A(e3)) < 0: F = F[:, ::-1]
    P = P+Nw*h[:, None]
    if wear is not None: P = wear(P, Nw)
    C = np.tile(A(col, float), (len(P), 1))*(.86+.28*fb(P, 3.1, seed+11, 3))[:, None]
    if tint is not None: C = tint(P, C)
    UV = None
    if uv_grain:      # grain runs along a
        ox, oy = R.rand(2); UV = np.zeros((len(F), 4, 2)); Q = q[F]; fn = np.abs(np.cross(Q[:, 1]-Q[:, 0], Q[:, 3]-Q[:, 0])+np.cross(Q[:, 3]-Q[:, 2], Q[:, 1]-Q[:, 2]))
        k = fn.argmax(1); across = np.where(k == 1, 2, 1)
        low = 1-(69.3+46.3*R.randint(11))/600+.004   # the scan's grain runs along u; one board keeps inside one scanned plank
        UV[:, :, 0] = Q[:, :, 0]/1.6+ox; UV[:, :, 1] = low+np.take_along_axis(Q, across[:, None, None].repeat(4, 1), 2)[:, :, 0]/4.2
        UV[k == 0, :, 0] = Q[k == 0, :, 2]/.25+oy
        V = P; use = V; OB.setdefault(name, []).append((V, F, UV, C));
        if org is not None: ORG[name] = A(org, float)
        return
    add(name, P, F, C=C, tile=tile, org=org)

STONE = lin(220, 198, 160); WOOD = lin(170, 138, 106); OLD = lin(136, 108, 84)
def socle():
    def run(wall, p0, p1, L0, L1):
        p0 = A(p0, float); p1 = A(p1, float); L = np.linalg.norm(p1-p0); t = (p1-p0)/L; n = A([t[1], -t[0]]); sg = (L1-L0)/L
        cut = [((o[1]-L0)/sg, (o[2]-L0)/sg) for o in OPEN if o[0] == wall and o[3] < SOC]
        cut = [(min(c)-.02, max(c)+.02) for c in cut]
        def stone(u, w, z, h):
            for a, b in cut:
                if u < b and u+w > a:
                    if u < a: w = a-u
                    else: w -= b-u; u = b
            if w < .045 or h < .035: return
            pr = R.uniform(.022, .042); gap = R.uniform(.004, .010); tip = R.uniform(-.010, .010); hh = h-gap
            o = np.r_[p0+t*(u+gap/2)+n*(pr-.14), z+.004+max(0, -tip)]; sd = int(R.randint(999))
            def bend(P, N, o=o, hh=hh, sd=sd):       # corners knocked about, edges not straight
                q = np.c_[P @ np.r_[t, 0], P[:, 2]]; k = (fb(P, 9, sd, 2)-.5)*.022; m = (fb(P, 9, sd+5, 2)-.5)*.018
                return P+np.c_[t[0]*k, t[1]*k, m*ss(.015, .06, P[:, 2])]
            slab(f'socle_{wall}__stone', o, np.r_[t*(w-gap), tip], (0, 0, hh-abs(tip)*.5), np.r_[n*.14, 0], max(3, int(w/.014)), max(3, int(hh/.012)), 5,
                 STONE*R.uniform(.66, 1.16)*A([1, R.uniform(.96, 1.02), R.uniform(.9, 1.05)]), tile=.7, rough=.009, rad=min(.015, hh*.25), seed=sd, wear=bend)
        u = -.035+R.rand()*.03
        while u < L+.03:
            w = min(R.uniform(.17, .52), L+.035-u)
            rows = R.choice([2, 3, 4], p=[.22, .50, .28]); hs = R.uniform(.5, 1.5, rows); hs *= SOC/hs.sum(); z = 0.
            for h in hs:
                x = 0.
                while x < w-.02:
                    ww = w-x if w-x < .20 else min(w-x, R.uniform(.07, .30))
                    if w-x-ww < .06: ww = w-x
                    stone(u+x, ww, z, h); x += ww
                z += h
            u += max(w, .05)
        # mortar behind the joints
        for a, b in zip([0]+[c[1] for c in cut], [c[0] for c in cut]+[L]):
            o = np.r_[p0+t*a+n*-.10, 0]; slab(f'socle_{wall}_mortar__lime', o, np.r_[t*(b-a), 0], (0, 0, SOC-.015), np.r_[n*.105, 0], int((b-a)/.05), 10, 3, lin(196, 180, 148), tile=1.6, rough=.004, rad=.01)
    run('f', (0, 0), (W, 0), 0, W); run('l', (0, D), (0, 0), D, 0); run('b', (W, D), (0, D), W, 0)
    run('wf', (W, WY0), (WX1, WY0), W, WX1); run('wr', (WX1, WY0), (WX1, WY1), WY0, WY1); run('wb', (WX1, WY1), (W, WY1), WX1, W)
def walls():
    wallface('f', (0, 0), (W, 0), 0, W, EV)
    wallface('l', (0, D), (0, 0), D, 0, EV, gable=True)
    wallface('b', (W, D), (0, D), W, 0, EV)
    wallface('r', (W, 0), (W, D), 0, D, EV, gable=True)
    wallface('wf', (W, WY0), (WX1, WY0), W, WX1, WEV, corner=(False, True))
    wallface('wr', (WX1, WY0), (WX1, WY1), WY0, WY1, WEV, gable=True)
    wallface('wb', (WX1, WY1), (W, WY1), WX1, W, WEV, corner=(True, False))
# ---------------------------------------------------------------- inside, reveals
def inner(name, o, a, b, col, ops=(), step=.04, tile=1.6, gable=0):
    o = A(o, float); a = A(a, float); b = A(b, float); La = np.linalg.norm(a); Lb = np.linalg.norm(b)
    U = lines([0, La]+[v for p in ops for v in p[:2]], step); V = lines([0, Lb]+[v for p in ops for v in p[2:]], step)
    u, v = np.meshgrid(U/La, V/Lb); u = u.ravel(); v = v.ravel()
    P = o+u[:, None]*a+v[:, None]*b
    if gable: P[:, 2] = o[2]+v*(Lb+SL*np.minimum(u*La, La-u*La))
    n = np.cross(a, b); n /= np.linalg.norm(n); P = P+n*((fb(P, 3, 15)-.5)*.018)[:, None]
    F = quads(len(U), len(V)); cu = (u*La)[F].mean(1); cv = (v*Lb)[F].mean(1); keep = np.ones(len(F), bool)
    for p in ops: keep &= ~((cu > p[0]) & (cu < p[1]) & (cv > p[2]) & (cv < p[3]))
    add(name, P, F[keep], C=np.tile(A(col), (len(P), 1))*(.8+.35*fb(P, 1.7, 16))[:, None], tile=tile)
def inside():
    c = LIME*.88
    def op(w, f): return [(*sorted((f(o[1]), f(o[2]))), o[3], o[4]) for o in OPEN if o[0] == w]
    i0, i1, j0, j1 = TH, W-TH, TH, D-TH
    inner('inside_wall_f__lime', (i1, j0, 0), (i0-i1, 0, 0), (0, 0, EV), c, op('f', lambda v: i1-v))
    inner('inside_wall_b__lime', (i0, j1, 0), (i1-i0, 0, 0), (0, 0, EV), c, op('b', lambda v: v-i0))
    inner('inside_wall_l__lime', (i0, j0, 0), (0, j1-j0, 0), (0, 0, EV), c, op('l', lambda v: v-j0), gable=1)
    inner('inside_wall_r__lime', (i1, j1, 0), (0, j0-j1, 0), (0, 0, EV), c, gable=1)
    a0, a1, b0, b1 = W, WX1-TH, WY0+TH, WY1-TH
    inner('inside_wing_f__lime', (a1, b0, 0), (a0-a1, 0, 0), (0, 0, WEV), c, op('wf', lambda v: a1-v))
    inner('inside_wing_b__lime', (a0, b1, 0), (a1-a0, 0, 0), (0, 0, WEV), c)
    inner('inside_wing_r__lime', (a1, b1, 0), (0, b0-b1, 0), (0, 0, WEV), c, gable=1)
    inner('inside_floor__mud', (i0, j0, .34), (i1-i0, 0, 0), (0, j1-j0, 0), MUD*.72, step=.03, tile=.8)
    inner('inside_wing_floor__mud', (a0, b0, .34), (a1-a0, 0, 0), (0, b1-b0, 0), MUD*.72, step=.05, tile=.8)
    for k in range(9):                                  # beams and boards of the upper floor
        x = i0+.25+k*(i1-i0-.5)/8
        slab('inside_beams__wood', (x-.07, j1+.05, 2.88), (0, j0-j1-.1, 0), (.14, 0, 0), (0, 0, .17), 90, 6, 7, OLD*.75*R.uniform(.8, 1.15), rough=.007, rad=.02, seed=k, uv_grain=True)
    x = i0
    while x < i1-.02:
        w = min(R.uniform(.18, .30), i1-x); slab('inside_boards__wood', (x+.004, j0, 3.055), (0, j1-j0, 0), (w-.008, 0, 0), (0, 0, .035), 40, 5, 1, OLD*R.uniform(.7, 1.1), rough=.002, rad=.005, uv_grain=True); x += w
    for name, org_, size, col in (('inside_bench__wood', (i1-.55, j0+.9, .72), (.45, 1.5, .07), OLD),):
        slab(name, org_, (0, size[1], 0), (size[0], 0, 0), (0, 0, size[2]), 60, 20, 3, col, rough=.004, rad=.012, uv_grain=True)
        for yy in (.1, 1.28): slab(name, (org_[0]+.04, org_[1]+yy, .34), (0, 0, .39), (.36, 0, 0), (0, .11, 0), 20, 14, 5, col*.8, rough=.004, rad=.012, uv_grain=True)
def frame_of(w):
    """wall: point at (along, depth into the wall) and the unit vectors"""
    t, n, p = {'f': ((1, 0, 0), (0, -1, 0), (0, 0, 0)), 'b': ((1, 0, 0), (0, 1, 0), (0, D, 0)), 'l': ((0, 1, 0), (-1, 0, 0), (0, 0, 0)), 'wf': ((1, 0, 0), (0, -1, 0), (0, WY0, 0))}[w]
    t, n, p = A(t, float), A(n, float), A(p, float)
    return (lambda s, dep, z: p+t*s-n*dep+A([0, 0, z])), t, n
def reveals():
    for w, a, b, z0, z1, k in OPEN:
        at, t, n = frame_of(w)
        for nm, o, e, ln in (('l', (a, 0, z0), (0, 0, z1-z0), 0), ('r', (b, 0, z1), (0, 0, z0-z1), 0), ('t', (a, 0, z1), (b-a, 0, 0), 1), ('s', (b, 0, z0), (a-b, 0, 0), 1)):
            if nm == 's' and k.startswith('door'): continue      # the stone sill is the floor of a doorway
            P0 = at(o[0], -.004, o[2]); ev = t*e[0]+A([0, 0, e[2]]); U = lines([0, 1], .012/max(.1, np.linalg.norm(ev))); V = lines([0, 1], .018/TH)
            u, v = np.meshgrid(U, V); u = u.ravel(); v = v.ravel(); P = P0+ev*u[:, None]-n*(v*(TH+.01))[:, None]
            cen = at((a+b)/2, TH/2, (z0+z1)/2); nr = cen-P; nr -= ev*((nr@ev)/(ev@ev))[:, None]; nr -= n*(nr@n)[:, None]; nr /= np.maximum(np.linalg.norm(nr, axis=1, keepdims=True), 1e-9)
            h = (fb(P, 8, 21)-.5)*.010-ss(.035, 0, v*TH)*.014
            P = P+nr*h[:, None]
            F = quads(len(U), len(V)); m = P[F[len(F)//2]];
            if np.cross(m[1]-m[0], m[3]-m[0])@nr[F[len(F)//2][0]] < 0: F = F[:, ::-1]
            C = wallcol(P, w, np.full(len(P), a), P[:, 2], n[:2], np.full(len(P), 99.))*(.96-.1*ss(0, .3, v))[:, None]
            add(f'window_{k}_reveal__lime' if k.startswith('win') else f'door_{k}_reveal__lime', P, F, C=C, tile=1.6)
def beam(name, w, a, b, z, h, dep=.20, pr=.035, col=OLD):
    at, t, n = frame_of(w)
    slab(name, at(a, -pr, z), t*(b-a), A([0, 0, h]), -n*dep, int((b-a)/.008), int(h/.008), 10, col*R.uniform(.62, .8), rough=.008, rad=.016, seed=int(R.randint(999)), uv_grain=True)
def dome(name, c, n, r, h, col, nu=20, nv=6):
    n = A(n, float); n /= np.linalg.norm(n); x = np.cross(n, (0, 0, 1)); x /= np.linalg.norm(x); y = np.cross(x, n)
    a = np.linspace(0, 2*math.pi, nu+1); e = np.linspace(0, math.pi/2, nv); aa, ee = np.meshgrid(a, e)
    P = A(c)+r*np.cos(ee).ravel()[:, None]*(np.cos(aa).ravel()[:, None]*x+np.sin(aa).ravel()[:, None]*y)+(h*np.sin(ee).ravel())[:, None]*n
    add(name, P, quads(nu+1, nv), col=col*R.uniform(.7, 1.15), tile=.2)
def torus(name, c, x, y, r, tr, col, org=None):
    x = A(x, float); y = A(y, float); z = np.cross(x, y); a = np.linspace(0, 2*math.pi, 49); b = np.linspace(0, 2*math.pi, 13); aa, bb = np.meshgrid(a, b)
    rad = np.cos(aa.ravel())[:, None]*x+np.sin(aa.ravel())[:, None]*y
    P = A(c)+rad*(r+tr*np.cos(bb.ravel()))[:, None]+z*(tr*np.sin(bb.ravel()))[:, None]
    add(name, P, quads(49, 13), col=col, tile=.2, org=org)
BRONZE = lin(146, 112, 66)
def leaf(name, w, x0, x1, z0, z1, dep, hinge, nails, ring=False):
    """one board leaf; hinge = the along coordinate of its pivot"""
    at, t, n = frame_of(w); th = .065 if nails else .045; org = at(hinge, dep+th/2, z0)
    nb = 2; bw = (x1-x0)/nb
    for i in range(nb):
        wd = bw-.006; base = WOOD*R.uniform(.62, .95)
        def tint(P, C, zb=z0): return C*(1-ss(.45, 0, P[:, 2]-zb+.2*(fb(P, 7, 5)-.5))[:, None]*.35)+ss(.45, 0, P[:, 2]-zb)[:, None]*.015
        slab(name, at(x0+i*bw+.003, dep, z0+.006+R.uniform(0, .008)), A([0, 0, z1-z0-.016]), t*wd, -n*th, int((z1-z0)/.007), int(wd/.007), 5, base, rough=.0032, rad=.008, seed=int(R.randint(999)), uv_grain=True, org=org, tint=tint)
    for zz in (z0+.22, (z0+z1)/2, z1-.24):      # ledges behind
        slab(name, at(x0+.02, dep+th-.004, zz), t*(x1-x0-.04), A([0, 0, .11]), -n*.035, 40, 8, 2, OLD*.8, rough=.003, uv_grain=True, org=org)
    for i, x in enumerate((hinge,)):            # pivot pegs, top and foot
        for zz in (z0-.035, z1-.04):
            slab(name, at(x-.025 if x > x0+.01 else x, dep+th/2-.025, zz), A([0, 0, .075]), t*.025, -n*.05, 6, 3, 5, OLD*.7, rough=.001, rad=.008, uv_grain=True, org=org)
    nm = name.replace('__wood', '_nails__bronze')
    ORG[nm] = org
    if nails:
        rows = np.arange(z0+.14, z1-.08, .215)
        for fx in (.08, bw-.06, bw+.06, 2*bw-.08):
            for zz in rows:
                dome(nm, at(x0+fx+R.uniform(-.008, .008), dep-.0015, zz+R.uniform(-.008, .008)), n, .015, .012, BRONZE)
    if ring:
        c = at(x1-.17, dep-.012, z0+1.06); dome(nm, c-n*.012, n, .035, .02, BRONZE*.8); torus(nm, c+n*.006+A([0, 0, -.06]), t, (0, 0, 1), .058, .010, BRONZE*.6)
def openings():
    for w, a, b, z0, z1, k in OPEN:
        at, t, n = frame_of(w); door = k.startswith('door'); mod = ('door_' if door else 'window_')+k
        if door:
            beam(mod+'_lintel__wood', w, a-.19, b+.19, z1-.01, .19, dep=.30)
            slab(mod+'_head__wood', at(a+.005, .10, z1-.135), t*(b-a-.01), A([0, 0, .13]), -n*.12, int((b-a)/.008), 16, 10, OLD*.7, rough=.004, uv_grain=True)
            m = (a+b)/2; top = z1-.14
            leaf(mod+'_leafL__wood', w, a+.012, m-.002, z0+.012, top, .16, a+.012, True, ring=True)
            leaf(mod+'_leafR__wood', w, m+.002, b-.012, z0+.012, top, .16, b-.012, True)
            slab(mod+'_sill__stone', at(a-.02, .03, z0-.16), t*(b-a+.04), A([0, 0, .16]), -n*.42, 90, 10, 30, STONE*.9, tile=.7, rough=.004, rad=.025,
                 wear=lambda P, N: P-A([0, 0, 1])*(np.exp(-(((P@t)-(a+b)/2)/.30)**2)*.022*(N[:, 2] > .3))[:, None])
        else:
            beam(mod+'_lintel__wood', w, a-.18, b+.18, z1-.008, .17)
            if w != 'l' or True:
                slab(mod+'_sill__stone', at(a-.07, -.055, z0-.085), t*(b-a+.14), A([0, 0, .09]), -n*.30, int((b-a)/.009), 9, 20, STONE*1.12, tile=.7, rough=.0045, rad=.012, seed=int(R.randint(999)))
            for e, x in ((0, a), (1, b-.05)):
                slab(mod+'_frame__wood', at(x, .17, z0), A([0, 0, z1-z0]), t*.05, -n*.08, 60, 4, 5, OLD*.65, rough=.002, uv_grain=True)
            m = (a+b)/2
            leaf(mod+'_leafL__wood', w, a+.045, m-.003, z0+.01, z1-.015, .19, a+.045, False)
            leaf(mod+'_leafR__wood', w, m+.003, b-.045, z0+.01, z1-.015, .19, b-.045, False)
    for w, a, b in (('f', 1.18, 2.36), ('b', 2.92, 4.08)):
        at, t, n = frame_of(w)
        # two steps: the upper one lies before the sill, the lower one reaches further
        for i, (z, out, half) in enumerate(((0., .50, .69), (.18, .27, .65))):
            m = (a+b)/2
            slab(f'step_{w}{i+1}__stone', at(m-half, -out, z+.002), t*(2*half), A([0, 0, .178]), -n*(out-.03), 150, 20, int(out/.012), STONE*R.uniform(.88, 1.0), tile=.7, rough=.006, rad=.03, seed=70+i,
                 wear=lambda P, N: P-A([0, 0, 1])*(np.exp(-(((P@t)-m)/.34)**2)*.020*ss(.4, .9, N[:, 2]))[:, None])
# ---------------------------------------------------------------- roof
CLAY = lin(213, 108, 62)
def claycol(P, k):
    tone = [(1, 1, 1), (1.10, 1.07, 1.0), (.82, .76, .74), (1.16, 1.18, 1.15), (.92, .98, 1.0), (1.0, .90, .84)][k % 6]
    C = CLAY*A(tone)*R.uniform(.80, 1.18)*(.82+.36*fb(P, 5, 91, 3))[:, None]
    bleach = ss(.46, .70, fb(P, 1.4, 93, 3)); C = C*(1-bleach[:, None]*.35)+lin(214, 160, 122)*bleach[:, None]*.35
    lich = ss(.66, .73, fb(P, 11, 95, 4))*ss(.50, .65, fb(P, 1.9, 96)); return C*(1-lich[:, None]*.5)+lin(150, 140, 112)*lich[:, None]*.5
def shell(name, M, o, u, v, prof, L, thick, nv, k, chip=.012, taper=0.):
    """a tile: cross profile prof = (across, height) points of the upper face, swept along v for length L"""
    pu, ph = prof[:, 0], prof[:, 1]; top = np.c_[pu, ph]; d = np.gradient(top, axis=0); nr = np.c_[-d[:, 1], d[:, 0]]; nr /= np.linalg.norm(nr, axis=1, keepdims=True)
    bot = top-nr*thick; ring = np.vstack([top, bot[::-1], top[:1]]); m = len(ring)
    tt = np.r_[0, .012, np.linspace(.03, .97, nv), .988, 1]; X = []
    for t in tt:
        r = ring.copy(); r[:, 0] *= 1-taper*t
        shrink = 1. if .01 < t < .99 else .9; cen = r[:-1].mean(0); r = cen+(r-cen)*A([1 if shrink == 1 else .992, shrink])
        X.append(np.c_[r[:, 0], np.full(m, t*L), r[:, 1]])
    nt = len(tt)
    for end in (0, -1):                           # closed ends
        a = X[end]; half = len(top); mid = (a[:half]+a[half:2*half][::-1])/2; c = np.vstack([mid, mid[::-1], mid[:1]])
        if end == 0: X.insert(0, c)
        else: X.append(c)
    q = np.vstack(X); F = quads(m, len(X))[:, ::-1]
    warp = R.uniform(-.006, .006, 3)
    q = q+A([0, 0, 1])*(warp[0]*np.sin(q[:, 1:2]/L*3.14).ravel()+warp[1]*(q[:, 0]*(q[:, 1]/L-.5))*5)[:, None]
    P = A(o)+q[:, :1]*A(u)+q[:, 1:2]*A(v)+q[:, 2:]*M
    P = P+np.c_[fb(P, 23, 101), fb(P, 23, 102), fb(P, 23, 103)]*.005-.0025
    P = P-M*(ss(.62, .82, fb(P, 55, 104, 3))*chip*(.25+ss(.12, 0, q[:, 1]/L)+.3*ss(.02, 0, thick/2-np.abs(q[:, 2]-q[:, 2].mean()))))[:, None]
    if np.dot(np.cross(u, v), M) < 0: F = F[:, ::-1]
    add(name, P, F, C=claycol(P, k), tile=.6)
def prof_pan(wd):
    h = wd/2; x = np.r_[-h, -h+.006, -h+.030, -h+.040, np.linspace(-h+.052, h-.052, 13), h-.040, h-.030, h-.006, h]
    z = np.r_[.030, .038, .036, .006, .0+.004*((x[4:17]/h)**2), .006, .036, .038, .030]
    return np.c_[x, z]
def prof_cover(wd=.17, ht=.100):
    x = np.linspace(-1, 1, 19); z = ht*(1-np.abs(x))**.8; z = np.where(np.abs(x) < .16, ht*(.86+.06*np.cos(x/.16*1.57)), z)
    return np.c_[x*wd/2, z+.004]
def prof_arc(wd, ht, up=1):
    """half round: up=1 a cover, up=-1 a channel"""
    a = np.linspace(math.pi, 0, 19); z = np.sin(a)**.85*ht
    return np.c_[np.cos(a)*wd/2, z+.004 if up > 0 else ht-z+.002]
PITCH = math.atan(SL)
def slope_frame(sd, y_ridge, z_ridge):
    """sd=-1 front slope, +1 back: down-slope vector and normal"""
    v = A([0, sd*math.cos(PITCH), -math.sin(PITCH)]); n = A([0, sd*math.sin(PITCH), math.cos(PITCH)]); return v, n
def roof_part(tag, x0, x1, yc, half, ev, smoke=None):
    zr = ev+SL*half+.10; ov = .34; LS = (half+ov)/math.cos(PITCH); ncol = int(round((x1-x0)/.257)); pw = (x1-x0)/ncol; nrow = int(round(LS/.39)); ex = LS/nrow; x = A([1., 0, 0])
    for sd in (-1, 1):
        v, n = slope_frame(sd, yc, zr); top = A([0, yc, zr])
        side = 'front' if sd < 0 else 'back'
        for i in range(ncol):
            for j in range(nrow):                  # laid from the eave up; the upper tile lies on the lower
                jit = R.uniform(-.005, .005, 3); o = top+x*(x0+pw*(i+.5)+jit[0])+v*(ex*j-.04+jit[1]*2)+n*(.002+abs(jit[2])*.5)
                tilt = R.uniform(-.018, .018); u = x*math.cos(tilt)+v*math.sin(tilt); vv = v*math.cos(tilt)-x*math.sin(tilt)
                vv2 = vv+n*.07; vv2 /= np.linalg.norm(vv2); nn = n-vv*.07; nn /= np.linalg.norm(nn)
                shell(f'roof_{tag}_{side}_pans__clay', nn, o, u, vv2, prof_arc(pw*.80, .042, -1), ex+.07, .020, 14, int(R.randint(6)), chip=.007)
        for i in range(ncol+1):
            for j in range(nrow):
                jit = R.uniform(-.009, .009, 3); o = top+x*(x0+pw*i+jit[0])+v*(ex*j-.035+jit[1]*2.5)+n*(.034+abs(jit[2]))
                tilt = R.uniform(-.035, .035); u = x*math.cos(tilt)+v*math.sin(tilt); vv = v*math.cos(tilt)-x*math.sin(tilt)
                vv2 = vv+n*.065; vv2 /= np.linalg.norm(vv2); nn = n-vv*.065; nn /= np.linalg.norm(nn)
                shell(f'roof_{tag}_{side}_covers__clay', nn, o, u, vv2, prof_arc(R.uniform(.152, .168), R.uniform(.076, .088)), ex+.065, .017, 14, int(R.randint(6)), chip=.008, taper=-.14)
        # boards under the tiles, rafter ends, the board along the eave
        xx = x0+.02
        while xx < x1-.03:
            w = min(R.uniform(.20, .34), x1-.02-xx)
            slab(f'roof_{tag}_boards__wood', top+x*(xx+.003)+v*.02+n*-.062, v*(LS-.07), x*(w-.006), n*.035, 30, 4, 1, OLD*.55*R.uniform(.8, 1.2), rough=.002, rad=.005, uv_grain=True); xx += w
        for xr in np.arange(x0+.28, x1-.15, .50):
            o = top+x*(xr-.065+R.uniform(-.02, .02))+v*(LS-.72)+n*-.225
            slab(f'roof_{tag}_rafters__wood', o, v*(.70+R.uniform(-.02, .02)), x*.13, n*.16, 80, 12, 14, OLD*.6*R.uniform(.8, 1.2), rough=.006, rad=.014, seed=int(R.randint(999)), uv_grain=True)
    nr = int((x1-x0)/.46); rl = (x1-x0)/nr                           # ridge tiles
    for i in range(nr):
        o = A([x0+rl*i-.01, yc, zr+.035+(i % 2)*.004+R.uniform(0, .004)])
        pr = prof_cover(.32, .13); pr[:, 1] += .004
        shell(f'roof_{tag}_ridge__clay', A([0, 0, 1.]), o, A([0, -1., 0]), A([1., 0, 0]), pr, rl+.045, .024, 18, int(R.randint(6)), taper=.07)
    slab(f'roof_{tag}_bed__mud', (x0+.03, yc-.075, zr-.045), (x1-x0-.06, 0, 0), (0, .15, 0), (0, 0, .085), int((x1-x0)/.04), 6, 3, MUD*.9, tile=.6, rough=.012, rad=.03)
    if smoke is not None:
        v, n = slope_frame(-1, yc, zr); o = A([smoke, yc, zr])+v*.36+n*.22
        slab('roof_smoke_stone__stone', o+v*.17+A([-.08, 0, -.085]), (.16, 0, 0), v*.10, n*.08, 12, 8, 6, STONE*.6, tile=.7, rough=.014, rad=.03)
        up = v+n*.34; up /= np.linalg.norm(up); nn = n-v*.34; nn /= np.linalg.norm(nn)
        shell('roof_smoke_tile__clay', nn, o-v*.08, A([.97, 0, 0])+up*.24, up-A([.24, 0, 0]), prof_cover(.30, .11), .60, .028, 22, 2)
def roof():
    roof_part('main', -.20, W+.16, D/2, D/2, EV, smoke=5.85)
    roof_part('wing', W+.005, WX1+.17, (WY0+WY1)/2, (WY1-WY0)/2, WEV)
def build():
    for f in (walls, socle, reveals, openings, roof, inside):
        f(); log(f.__name__, 'triangles so far', int(sum(len(p[1])*(p[1].shape[1]-2) for v in OB.values() for p in v)))
# ---------------------------------------------------------------- textures (all from code, but the wood, a CC0 scan)
def pnoise(n, cut_lo, cut_hi, seed, power=1.0):
    rs = np.random.RandomState(seed); f = np.fft.rfft2(rs.standard_normal((n, n)).astype(np.float32)); ky = np.fft.fftfreq(n)*n; kx = np.fft.rfftfreq(n)*n
    k = np.sqrt(ky[:, None]**2+kx[None, :]**2)+1e-6; f *= ((k >= cut_lo) & (k <= cut_hi))/k**power; a = np.fft.irfft2(f, s=(n, n)).astype(np.float32); return a/(a.std()+1e-9)
def normal_of(h, size):
    n = h.shape[0]; dx = (np.roll(h, -1, 1)-np.roll(h, 1, 1))*n/(2*size); dy = (np.roll(h, -1, 0)-np.roll(h, 1, 0))*n/(2*size)
    N = np.dstack([-dx, -dy, np.ones_like(h)]); N /= np.linalg.norm(N, axis=2, keepdims=True); return N*.5+.5
def maps(kind, n):
    """colour detail (near white, the paint is in the vertex colour), normal, roughness; size in metres"""
    size = {'lime': 1.6, 'mud': .6, 'stone': .7, 'clay': .6, 'bronze': .2}[kind]; s = {'lime': 1, 'mud': 2, 'stone': 3, 'clay': 4, 'bronze': 5}[kind]
    a = pnoise(n, 3, 40, s, .9); b = pnoise(n, 40, 300, s+10, .6); c = pnoise(n, 300, n*.45, s+20, .3)
    if kind == 'lime':
        trow = pnoise(n, 5, 30, 31, 1.2); grain = np.maximum(c, 0); pit = ss(2.9, 3.8, pnoise(n, 120, 420, 33, .2)); crack = 0
        h = .0008*trow+.00018*b+.00008*grain-.0012*pit-.0009*crack; col = .89+.013*a+.014*b+.016*c-.06*pit; rough = .9
    elif kind == 'mud':
        straw = ss(1.6, 2.4, pnoise(n, 60, 250, 41, .2)); h = .002*a+.0012*b+.0005*c+.001*straw; col = .82+.07*a+.06*b+.05*c+.12*straw; rough = .95
    elif kind == 'stone':
        pit = ss(1.4, 2.6, pnoise(n, 30, 160, 43, .5)); h = .004*a+.0014*b+.0004*c-.003*pit; col = .82+.08*a+.05*b+.04*c-.14*pit; rough = .88
    elif kind == 'clay':
        pit = ss(1.8, 2.8, pnoise(n, 60, 250, 45, .3)); h = .0009*a+.0005*b+.00025*c-.001*pit; col = .85+.05*a+.035*b+.035*c-.14*pit; rough = .8
    else: h = .0004*a+.0001*c; col = .8+.1*a+.05*b; rough = .42
    col = np.clip(col, 0, 1)
    return np.dstack([col]*3), normal_of(h, size), rough
def build_blender(out, glb):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scans = os.path.abspath(os.environ.get('PROPS_SCANS', '/tmp/scans'))+'/weathered_brown_planks/'
    def img(name, a, data=False):
        os.makedirs(out+'/tex', exist_ok=True); n = a.shape[0]; im = bpy.data.images.new(name, n, n, alpha=True); im.colorspace_settings.name = 'Non-Color' if data else 'sRGB'
        px = np.ones((n, n, 4), np.float32); px[:, :, :3] = a; im.pixels.foreach_set(px.ravel()); im.filepath_raw = f'{out}/tex/{name}.{"png" if data and name.endswith("_n") else "jpg"}'; im.file_format = 'PNG' if im.filepath_raw.endswith('png') else 'JPEG'; im.save(quality=92)
        im2 = bpy.data.images.load(im.filepath_raw); im2.colorspace_settings.name = im.colorspace_settings.name; bpy.data.images.remove(im); return im2
    M = {}
    def material(kind):
        if kind in M: return M[kind]
        if kind == 'wood':
            im = bpy.data.images.load(scans+'diff.jpg'); n = im.size[0]; a = np.empty(n*n*4, np.float32); im.pixels.foreach_get(a); a = a.reshape(n, n, 4)[:, :, :3]
            g = a@A([.3, .55, .15], np.float32); g = g/g.mean(); col = np.clip((.62*g[:, :, None]*.6+a/a.mean()*.62*.4), 0, 1); h = (g-g.mean())*.0018
            d, nr, rough = col, normal_of(h.astype(np.float32), 1.6), .72
        else: d, nr, rough = maps(kind, 4096 if kind in ('lime',) else 2048)
        m = bpy.data.materials.new('M_'+kind); m.use_nodes = True; T = m.node_tree; b = T.nodes['Principled BSDF']; b.inputs['Roughness'].default_value = rough
        if kind == 'bronze': b.inputs['Metallic'].default_value = .85
        t = T.nodes.new('ShaderNodeTexImage'); t.image = img(kind+'_c', d.astype(np.float32)); vc = T.nodes.new('ShaderNodeVertexColor'); vc.layer_name = 'Col'
        mx = T.nodes.new('ShaderNodeMix'); mx.data_type = 'RGBA'; mx.blend_type = 'MULTIPLY'; mx.inputs['Factor'].default_value = 1
        T.links.new(t.outputs['Color'], mx.inputs['A']); T.links.new(vc.outputs['Color'], mx.inputs['B']); T.links.new(mx.outputs['Result'], b.inputs['Base Color'])
        tn = T.nodes.new('ShaderNodeTexImage'); tn.image = img(kind+'_n', nr.astype(np.float32), True); nm = T.nodes.new('ShaderNodeNormalMap'); T.links.new(tn.outputs['Color'], nm.inputs['Color']); T.links.new(nm.outputs['Normal'], b.inputs['Normal'])
        M[kind] = m; return m
    total = 0
    for name, parts in OB.items():
        kind = name.split('__')[1]; base = 0; V = []; F = []; UV = []; C = []
        for v, f, uv, c in parts: V.append(v); F.append(f+base); UV.append(uv.reshape(-1, 2)); C.append(c); base += len(v)
        V = np.vstack(V); F = np.vstack(F); UV = np.vstack(UV); C = np.vstack(C)
        # glTF wants 1 - v, Blender's exporter does that itself
        gain = {'lime': 1.22, 'mud': 1.3, 'stone': 1.25, 'clay': 1.25, 'wood': 1.35, 'bronze': 1.2}[kind]
        org = ORG.get(name, np.zeros(3)); me = bpy.data.meshes.new(name); n, m = len(V), len(F)
        me.vertices.add(n); me.vertices.foreach_set('co', (V-org).astype(np.float32).ravel()); k = F.shape[1]; me.loops.add(m*k); me.loops.foreach_set('vertex_index', F.ravel().astype(np.int32))
        me.polygons.add(m); me.polygons.foreach_set('loop_start', np.arange(0, m*k, k, dtype=np.int32))
        me.update(calc_edges=True)
        me.uv_layers.new(name='UVMap').data.foreach_set('uv', UV.astype(np.float32).ravel())
        ca = me.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT'); ca.data.foreach_set('color', np.c_[np.clip(C*gain, 0, 1), np.ones(n)].astype(np.float32).ravel())
        me.polygons.foreach_set('use_smooth', np.ones(m, bool)); me.set_sharp_from_angle(angle=math.radians(42))
        me.materials.append(material(kind)); o = bpy.data.objects.new(name, me); o.location = org; bpy.context.scene.collection.objects.link(o); total += m*(k-2)
    S = bpy.context.scene.collection.objects
    for o in [o for o in S if '_nails__' in o.name]:       # nails and ring hang on their leaf
        o.parent = S[o.name.replace('_nails__bronze', '__wood')]; o.location = (0, 0, 0)
    OB.clear(); log('blender objects', len(bpy.context.scene.objects), 'triangles', total)
    if glb:
        bpy.ops.export_scene.gltf(filepath=glb, export_format='GLB', export_yup=True, export_image_format='AUTO')
        log('GLB', os.path.getsize(glb)//1000000, 'MB')
# ---------------------------------------------------------------- pictures
VIEWS = {  # camera, target, lens mm, open doors
 'front': ((5.2, -21, 3.2), (5.2, 0, 3.4), 60, False), 'q': ((-8.5, -16.5, 3.4), (4.6, 1.0, 3.2), 57, False), 'back': ((5.2, 26.8, 3.2), (5.2, D, 3.4), 60, False),
 'roof': ((2.6, -2.6, 7.6), (4.4, 1.2, 6.3), 40, False), 'door': ((2.55, -2.65, 1.62), (1.76, .1, 1.40), 33, False),
 'plaster': ((-.30, -.46, 1.22), (.10, .02, 1.05), 32, False),
 'mid': ((-1.1, -4.9, 1.75), (1.7, 0, 1.55), 35, False), 'eave': ((1.55, -.92, 5.70), (2.05, -.30, 5.90), 32, False), 'band': ((3.05, -.60, .82), (3.35, 0, .55), 32, False), 'open': ((1.9, -2.0, 1.96), (2.4, 2.5, 1.35), 24, True)}
def render(out, views):
    import bpy
    from mathutils import Vector as V
    sc = bpy.context.scene
    bpy.ops.mesh.primitive_plane_add(size=120, location=(0, 0, -.003)); f = bpy.context.object; m = bpy.data.materials.new('floor'); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (.46, .43, .39, 1); b.inputs['Roughness'].default_value = .95; f.data.materials.append(m)
    l = bpy.data.lights.new('s', 'SUN'); l.energy = 3.4; l.angle = .02; l.color = (1, .93, .82); sun = bpy.data.objects.new('s', l); sc.collection.objects.link(sun)
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; g = w.node_tree.nodes['Background']; g.inputs[0].default_value = (.68, .68, .70, 1); g.inputs[1].default_value = .72
    r = sc.render; r.engine = 'CYCLES'; sc.cycles.samples = int(os.environ.get('PROPS_RAYS', 48)); sc.cycles.use_denoising = True; sc.view_settings.view_transform = 'Standard'; sc.view_settings.exposure = -.12
    r.resolution_x = 1600; r.resolution_y = 1200; r.image_settings.file_format = 'JPEG'; r.image_settings.quality = 92
    cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co; cam.clip_start = .02
    for v in views:
        if v == 'open':                          # a soft light in the room, for the picture only
            al = bpy.data.lights.new('room', 'AREA'); al.energy = 30; al.size = 1.2; al.color = (1, .82, .62); ao = bpy.data.objects.new('room', al); sc.collection.objects.link(ao); ao.location = (3.6, 1.6, 2.6)
        p, t, lens, opened = VIEWS[v]; co.location = p; co.rotation_euler = (V(t)-V(p)).to_track_quat('-Z', 'Y').to_euler(); cam.lens = lens
        sun.rotation_euler = (math.radians(50), 0, math.radians(-38) if v != 'back' else math.radians(148))
        if v == 'plaster': sun.rotation_euler = (math.radians(58), 0, math.radians(8))
        sc.view_settings.exposure = .55 if opened else -.12
        for o in sc.objects:
            if o.name.startswith('door_door_front_leaf') and '_nails' not in o.name: o.rotation_euler = (0, 0, math.radians(100 if 'leafL' in o.name else -75) if opened else 0)
        r.filepath = f'{out}/{v}.jpg'; bpy.ops.render.render(write_still=True); log('picture', v)
if __name__ == '__main__':
    if '--' in sys.argv: sys.argv = sys.argv[:1]+sys.argv[sys.argv.index('--')+1:]
    piece = sys.argv[1]; build()
    if piece == 'dry':
        P = np.vstack([p[0] for v in OB.values() for p in v]); log('box', P.min(0).round(2), P.max(0).round(2), 'bad numbers', int((~np.isfinite(P)).sum()), 'objects', len(OB)); sys.exit(0)
    out = os.path.abspath(sys.argv[2]); os.makedirs(out, exist_ok=True)
    build_blender(out, out+'/house1.glb' if piece == 'house_glb' else None)
    if piece != 'house_glb': render(out, [piece.split('_')[-1]])
    import shutil; shutil.rmtree(out+'/tex', ignore_errors=True)
