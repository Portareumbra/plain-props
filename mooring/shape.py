"""shape.py <out folder> <scans folder> [texture size] : mooring post with hawser. Every form and every map is counted here with numpy; scene.py only makes meshes and pictures.
Lengths in metres, z up, quay at z = 0. One function r(angle, height) is the wood for the mesh, the maps and the rope."""
import sys, math, time, numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter1d, gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.interpolate import CubicSpline
OUT = sys.argv[1]; T0 = time.time(); TS = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
pi, tau = math.pi, 2*math.pi; F = np.float32
H, Z0, R0 = .90, -.06, .150          # height over the quay, foot below it, mean radius
RR = .019                            # the rope: 38 mm thick
ZG = .555                            # height of the hitch
ZB, WB, TB = .800, .044, .0048       # iron band: middle, width, thickness
CR = [(-1.95, .0085, .02, .50, .026), (-.55, .0050, .30, .26, .016), (.75, .0068, .12, .40, .022), (2.05, .0042, .42, .20, .014), (3.05, .0060, .20, .55, .020), (-2.75, .003, .55, .13, .010), (1.45, .0026, .62, .10, .008)]
#      angle, width at the rim, how near the heart (share of radius), length down the side, depth
RG = np.random.default_rng(12)
def log(*a): print(f'[{time.time()-T0:5.0f}s]', *a, flush=True)
def ss(x, a, b): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)
def grid(seed, nu, nv, U, V, wrap=True):
    "value noise, mean 0, about -1..1; nu cells round, nv cells up; U, V in 0..1 as axes"
    g = np.random.default_rng(seed).normal(0, .5, (nv+3, nu)).astype(F)
    a = (U*nu) % nu; i = a.astype(int) % nu; f = (a-np.floor(a)).astype(F); f = f*f*(3-2*f); b = np.clip(V*nv, 0, nv+1.999); j = b.astype(int); h = (b-j).astype(F); h = h*h*(3-2*h)
    G = g[:, i]*(1-f)+g[:, (i+1) % nu]*f
    return G[j]*(1-h)[:, None]+G[j+1]*h[:, None]
def wander(seed, t): r = np.random.default_rng(seed); return sum(r.uniform(.4, 1)/k*np.sin(t*k*r.uniform(18, 26)+r.uniform(0, 6)) for k in (1, 2.3, 5.1))
def adiff(a, b): return (a-b+pi) % tau-pi

# ---------------------------------------------------------------- the wood
def field(n):
    "r over (height rows, angle columns)"
    U = ((np.arange(n)+.5)/n).astype(F); V = U.copy(); P = U*tau-pi; Z = Z0+V*(H-Z0)
    base = lambda z: R0+.0055*(1-ss(z, 0, .9))-.001
    R = np.full((n, n), 1., F)
    g = np.random.default_rng(5); nc = 11; z = Z0-.05; row = 0
    while z < H+.06:                                   # adze: every blow is a flat, slightly hollow cut; the wood is what all blows leave
        for c in range(nc):
            p0 = (c+.5*(row % 2)*.35+g.uniform(-.27, .27))/nc*tau-pi; zc = z+g.uniform(-.028, .028)
            ap = base(zc)*(.966+.006*math.sin(2*p0+1))+g.normal(0, .0015); tilt = g.normal(0, .035); sk = g.normal(0, .06); rc = g.uniform(.24, .42)
            i0, i1 = np.searchsorted(Z, [zc-.11, zc+.11]); d = adiff(P, p0); jj = np.nonzero(np.abs(d) < .62)[0]
            if i1 <= i0: continue
            dz = (Z[i0:i1]-zc)[:, None]; x = (np.sin(d[jj])*.15)[None]; s = (ap+dz*tilt+(dz+x*.25)**2/(2*rc)+x*sk*.3+x*x*.9)/np.cos(d[jj])[None]
            R[np.ix_(range(i0, i1), jj)] = np.minimum(R[np.ix_(range(i0, i1), jj)], s)
        z += g.uniform(.056, .072); row += 1
    for p0, zc, ap, t in ((-1.15, H+.008, .137, .55), (.25, H+.004, .139, .7), (2.5, H+.01, .135, .5), (-2.6, .33, .1465, .05), (-.9, .24, .1475, -.08)):   # knocks: the rim has lost pieces
        d = adiff(P, p0); i0 = np.searchsorted(Z, zc-.09); dz = (Z[i0:]-zc)[:, None]; jj = np.nonzero(np.abs(d) < .5)[0]; k = slice(i0, None)
        s = (ap-dz*t*(1 if zc > .5 else 0)+(0 if zc > .5 else 1)*dz**2*4)/np.cos(d[jj])[None]+.0012*grid(int(zc*1000)+77, 60, 160, U, V)[i0:][:, jj]
        R[i0:, :][:, jj] = np.minimum(R[i0:, :][:, jj], s)
    px = (H-Z0)/n; R = gaussian_filter(R, (.0011/px, .0009/(tau*R0/n)), mode=('nearest', 'wrap'))
    R += .0016*grid(3, 5, 6, U, V)+.0007*grid(4, 14, 9, U, V)
    # the rope has worn a waist, most at the front where the hitch sits; the edges of the blows are gone there
    zz = Z[:, None]+.006*np.sin(2*P)[None]; w = ss(zz, ZG-.105, ZG-.055)*(1-ss(zz, ZG+.055, ZG+.10)); round_ = .1415+.0012*np.sin(3*P+1)[None]+.0011*np.cos((zz-ZG)/(2*RR)*tau/1.0)
    R = R*(1-w*.93)+round_*w*.93
    # seat of the iron
    i0, i1 = np.searchsorted(Z, [ZB-WB/2, ZB+WB/2]); m = np.partition(R[i0:i1], -max(1, (i1-i0)//8), axis=0)[-max(1, (i1-i0)//8)]; k = max(3, int(n*.03)); m = gaussian_filter1d(maximum_filter1d(m, k, mode='wrap'), n*.018, mode='wrap')-.0012
    a = (ss(Z, ZB-WB/2-.004, ZB-WB/2+.001)*(1-ss(Z, ZB+WB/2-.001, ZB+WB/2+.004)))[:, None]; R = np.where(a > 0, np.minimum(R, m[None]*a+(1-a)*9*.02+(1-a)*R), R)
    # rounded rim
    b = .015+.006*grid(8, 9, 1, U, V)[:1]; t = np.clip((Z[:, None]-(H-b))/b, 0, 1)*.93; R -= b*(1-np.sqrt(1-t*t))
    crack = np.zeros_like(R)
    for q, (p0, w0, inn, L, dep) in enumerate(CR):
        down = np.clip((H-Z)/L, 0, 1.2); wz = w0*np.clip(1-down, 0, 1)**.7*(1+.25*wander(q+50, Z*3)); wz = np.maximum(wz, 1e-5)[:, None]; c = p0+.0042/R0*wander(q, Z)*ss(H-Z, 0, .05)+(H-Z)*.05*math.sin(q*2.1)
        x = np.abs(adiff(P[None], c[:, None]))*R0; k = np.clip(1-x/(wz*.62), 0, 1); crack = np.maximum(crack, k); R -= dep*np.clip(1-down, 0, 1)[:, None]**.5*k**.75+.0006*np.exp(-(x/(wz*1.5+.001))**2)*(wz > 2e-5)
    g = np.random.default_rng(31)
    for _ in range(38):                                # hair cracks along the grain
        p0, zc, L, w0 = g.uniform(-pi, pi), g.uniform(.0, .88), g.uniform(.03, .16), g.uniform(.0003, .0011); i0, i1 = np.searchsorted(Z, [zc-L/2, zc+L/2])
        if i1-i0 < 3: continue
        zz = Z[i0:i1]; c = p0+.010*wander(int(p0*1000)+9000, zz); wz = w0*np.sqrt(np.clip(1-((zz-zc)/(L/2))**2, 0, 1))+1e-5; d = adiff(P[None], c[:, None])*R0; jj = np.nonzero(np.abs(d).min(0) < .003)[0]; k = np.clip(1-np.abs(d[:, jj])/wz[:, None], 0, 1)*(1-.85*w[i0:i1][:, jj]); ix = np.ix_(range(i0, i1), jj); R[ix] -= .0035*k**.8; crack[ix] = np.maximum(crack[ix], k)
    return U, P, Z, R, crack, w, m
def top(x, y):
    "height of the head and how deep in a crack, for points on it"
    r = np.hypot(x, y); p = np.arctan2(y, x); z = H+.055*(x*.6-y*.8)*.9-.0045*(r/.14)**2*ss(r, .02, .15)
    c = np.zeros_like(r); e = np.clip(r/.140, 0, 1.1); g = np.random.default_rng(17)
    for _ in range(9):                                 # the head was hewn too: shallow cuts
        a, o, d = g.uniform(0, pi), g.uniform(-.1, .1), g.uniform(.0005, .0014); q = x*math.cos(a)+y*math.sin(a)-o; z = z-d*np.exp(-(q/.022)**2)
    for q, (p0, w0, inn, L, dep) in enumerate(CR):
        w = w0*np.clip((e-inn)/(1-inn), 0, 1)**.8*(1+.2*wander(q+80, r*4)); d = np.abs(adiff(p, p0+.05*(1-e)*wander(q+20, r*1.5)*1.2))*r; k = np.where(w > 2e-5, np.clip(1-d/(np.maximum(w, 1e-5)*.62), 0, 1), 0)*(np.cos(adiff(p, p0)) > 0); c = np.maximum(c, k); z = z-dep*1.1*np.clip((e-inn)/(1-inn)*1.5, 0, 1)*k**.75
    for q, (p0, L, w0) in enumerate(((.2, .36, .0030), (1.9, .30, .0024), (3.6, .42, .0028), (4.9, .26, .0020), (5.6, .5, .0016))):                          # star in the heart
        w = w0*np.sqrt(np.clip(1-e/L, 0, 1))+1e-6; d = np.abs(adiff(p, p0+.35*wander(q+120, r*2)*e))*r; k = np.clip(1-d/w, 0, 1)*(np.cos(adiff(p, p0)) > 0)*(e < L); c = np.maximum(c, k); z = z-.006*k**.8
    return z, c, p
def sample(A, fi, fj): return map_coordinates(A, [fi, fj], order=1, mode='grid-wrap') if A.shape[0] == 0 else map_coordinates(np.pad(A, ((0, 0), (1, 1)), mode='wrap'), [np.clip(fi, 0, A.shape[0]-1), fj+1], order=1, mode='nearest')
U, P, Z, R, crack, waist, seat = field(TS); log('wood', TS, 'radius', R.min().round(4), R.max().round(4))
def wood_r(p, z): return sample(R, (z-Z0)/(H-Z0)*TS-.5, ((p+pi) % tau)/tau*TS-.5)
NT, NZ = 1000, 860
den = np.ones(8000); pg = (np.arange(8000)+.5)/8000*tau-pi
for q, c in enumerate(CR): den += 3.5*np.exp(-(adiff(pg, c[0])/.055)**2)
cum = np.r_[0, np.cumsum(den)]; cum /= cum[-1]; th = np.interp(np.arange(NT)/NT, cum, np.linspace(-pi, pi, 8001))
tz = np.linspace(0, 1, NZ); tz = tz-.35*np.sin(tz*tau)/tau*0
zz = Z0+tz*(H-Z0); rr = sample(R, (tz*TS-.5)[:, None]*np.ones((1, NT)), ((th+pi)/tau*TS-.5)[None]*np.ones((NZ, 1))).astype(np.float64)
X = rr*np.cos(th); Y = rr*np.sin(th); tiltz = ss(zz, .86, H)[:, None]*0
ZZ = zz[:, None]*np.ones((1, NT)); lim = top(X, Y)[0]; lift = lim-H                      # the side ends where the head begins
ZZ = np.where(zz[:, None] > .70, np.minimum(ZZ+np.clip(lift, -.02, .02)*ss(zz, .85, H)[:, None], lim), ZZ); ZZ[-1] = lim[-1]
fr = np.linspace(0, 1, 190)**1.25; X2 = X[-1]*(1-fr[:, None]); Y2 = Y[-1]*(1-fr[:, None]); Z2 = top(X2, Y2)[0]; Z2[0] = ZZ[-1]; Z2[-1] = Z2[-1].mean()
save = dict(side=np.stack([X, Y, ZZ], -1).astype(F), side_u=((np.r_[th, pi]+pi)/tau).astype(F), side_v=tz.astype(F), head=np.stack([X2, Y2, Z2], -1).astype(F)); HS = .34

# ---------------------------------------------------------------- the rope: a path, then a small simulation with weight, stiffness and contact
ds = .008; Rc = lambda p, z: wood_r(np.asarray(p), np.asarray(z))
def cyl(p, z, up): r = .1415+RR+up; return np.stack([r*np.cos(p), r*np.sin(p), z], -1)
f = -pi/2; a = np.linspace(-.50, tau*2+.50, 700); D = .62
t = a/tau; z = np.zeros_like(a); up = np.zeros_like(a)
m1 = a < tau-D; m3 = a > tau+D; m2 = ~(m1 | m3)
z[m1] = -RR*(1+2*ss(a[m1], .55, tau-D)); z[m3] = RR*(3-2*ss(a[m3], tau+D, 2*tau-.55)); q = (a[m2]-tau)/D; z[m2] = 3*RR*np.sin(q*pi/2)*np.abs(np.sin(q*pi/2))**.05; up[m2] = 2*RR*np.clip(1.25*np.cos(q*pi/2)**.7, 0, 1)
hitch = cyl(f+a, ZG+z, up)
C = np.array([-.47, -.36]); ga = np.linspace(2.05, 2.05+tau*1.75, 40); gr = np.linspace(.245, .158, 40); coil = np.stack([C[0]+gr*np.cos(ga), C[1]+gr*np.sin(ga), np.full(40, RR)], -1)
S = np.array([[-.24, -.085, ZG-RR-.01], [-.36, -.035, ZG-.10], [-.445, -.02, .27], [-.50, -.045, .10], [-.545, -.09, .03]]); E = np.array([[.235, -.088, ZG+RR-.012], [.345, -.045, ZG-.07], [.42, -.03, .29], [.475, -.055, .11], [.53, -.12, .027], [.575, -.23, RR], [.555, -.35, RR], [.47, -.44, RR], [.40, -.475, RR]])
K = np.concatenate([coil[::-1][:-1], S[::-1], hitch[::12], E]); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(K, axis=0), axis=1))]; sp = CubicSpline(l, K); q = sp(np.linspace(0, l[-1], 6000)); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; n = int(l[-1]/ds); x = np.stack([np.interp(np.linspace(0, l[-1], n), l, q[:, i]) for i in range(3)], -1); ds = l[-1]/(n-1)
ih = np.linalg.norm(x[:, :2], axis=1) < .24; near0 = x.copy(); v = np.zeros_like(x); CC = 1.96*RR; skip = int(.075/ds); log('rope', round(l[-1], 2), 'm', n, 'points')
pairs = None; import os; CACHE = f'{OUT}/rope_path.npy'; HAVE = os.path.exists(CACHE)
TXT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rope.txt')         # the finished path, millimetres; delete it to simulate again
if HAVE: x = np.load(CACHE); v = x*0
elif os.path.exists(TXT): x = np.loadtxt(TXT)/1000; v = x*0; HAVE = True
for it in range(0 if HAVE else 4200):
    o = x.copy(); v *= .965; v[:, 2] -= .0000045; gnd = x[:, 2] < RR*1.05; v[gnd, :2] *= .6; v[ih] *= .3; x = x+v
    for sub in range(5):
        for s_ in (0, 1):
            d = x[1+s_::2]-x[s_:-1:2]; k = np.linalg.norm(d, axis=1, keepdims=True); c = d*(.5*(1-ds/k)); x[s_:-1:2] += c; x[1+s_::2] -= c
        for st, kk in ((1, .10), (5, .05)):             # stiffness: each point drawn to the middle of its neighbours, sharp bends most
            d = (x[:-2*st]+x[2*st:])/2-x[st:-st]; x[st:-st] += d*kk*.5; x[:-2*st] -= d*kk*.25; x[2*st:] -= d*kk*.25
        if it % 6 == 0 and sub == 0:
            pairs = cKDTree(x).query_pairs(CC*1.25, output_type='ndarray'); pairs = pairs[np.abs(pairs[:, 0]-pairs[:, 1]) > skip]
        if len(pairs):
            d = x[pairs[:, 1]]-x[pairs[:, 0]]; k = np.linalg.norm(d, axis=1, keepdims=True); c = d/k*np.clip(CC-k, 0, None)*.28; np.add.at(x, pairs[:, 0], -c); np.add.at(x, pairs[:, 1], c)
        r = np.linalg.norm(x[:, :2], axis=1); inn = (r < .2) & (x[:, 2] < H)
        if inn.any(): q = x[inn]; need = Rc(np.arctan2(q[:, 1], q[:, 0]), q[:, 2])+RR*.985; w = np.maximum(need/r[inn], 1)[:, None]; x[inn, :2] *= w
        x[:, 2] = np.maximum(x[:, 2], RR)
        x[ih] += (near0[ih]-x[ih])*.004
    v = x-o; b = np.linalg.norm(v, axis=1, keepdims=True); v *= np.minimum(1, .002/np.maximum(b, 1e-9))
np.save(CACHE, x); x = gaussian_filter1d(x, 1.2, axis=0, mode='nearest'); d = np.linalg.norm(x[:, :2], axis=1)-Rc(np.arctan2(x[:, 1], x[:, 0]), x[:, 2])-RR; inn = (np.linalg.norm(x[:, :2], axis=1) < .2)
pr = cKDTree(x).query_pairs(3*RR, output_type='ndarray'); pr = pr[np.abs(pr[:, 0]-pr[:, 1]) > skip]; dd = np.linalg.norm(x[pr[:, 0]]-x[pr[:, 1]], axis=1)
log('CLEARANCE mm: rope to wood least', (d[inn].min()*1000).round(2), 'typical', (np.median(d[inn])*1000).round(2), '| rope to rope least', ((dd.min()-2*RR)*1000).round(2), '| lowest over quay', ((x[:, 2].min()-RR)*1000).round(2), '| last speed mm', (np.abs(v).max()*1000).round(4))
# strands
L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]; LT = L[-1]; sp = CubicSpline(L, x); step = .003; ns = int(LT/step); s = np.linspace(0, LT, ns); C0 = sp(s); T = sp(s, 1); T /= np.linalg.norm(T, axis=1, keepdims=True)
N = np.zeros_like(T); q = np.cross(T[0], [0, 0, 1.]); N[0] = q/np.linalg.norm(q)
for i in range(1, ns): q = N[i-1]-T[i]*(N[i-1]@T[i]); N[i] = q/np.linalg.norm(q)
B = np.cross(T, N); LAY, rs, NY, PV = .125, RR/2.1547*1.055, 15, 4; hr = RR-rs; YL = -.105; nr = NY*PV
fray0 = LT-.115                                       # from here on the strands come apart
save.update(rope_len=LT, rope_c=C0.astype(F))
def strand(k):
    ps = tau*s/LAY+k*tau/3; o = ss(s, fray0, LT)[:, None]; ps = ps-o[:, 0]*1.5; e = np.cos(ps)[:, None]*N+np.sin(ps)[:, None]*B; c = C0+e*(hr*(1+1.35*o**1.3)); lo = c[:, 2]-rs*1.0; c[:, 2] -= np.minimum(lo, 0)+o[:, 0]**2*np.clip(lo, 0, None)*.8
    t_ = np.gradient(c, axis=0); t_ /= np.linalg.norm(t_, axis=1, keepdims=True); e = e-t_*(e*t_).sum(1, keepdims=True); e /= np.linalg.norm(e, axis=1, keepdims=True); return c, t_, e, np.cross(t_, e)
ya = np.arange(nr+1)/nr*tau; prof = np.sqrt(np.abs(np.cos(ya*NY/2))); SV = []; ST = []
for k in range(3):
    c, t_, e, b_ = strand(k); g = np.random.default_rng(60+k); al = ya[None]+(tau*s/YL)[:, None]; ywob = gaussian_filter1d(g.normal(0, 1, (ns, NY)), 10, axis=0)*3; iy = ((ya/tau*NY+.5).astype(int)) % NY
    rad = rs*(.905+.105*prof[None]+.012*ywob[:, iy]*prof[None]); SV.append((c[:, None]+(np.cos(al)[..., None]*e[:, None]+np.sin(al)[..., None]*b_[:, None])*rad[..., None]).astype(F)); ST.append((c, t_, e, b_, al))
    low = (-SV[-1][..., 2]).max(); SV[-1][..., 2] = np.maximum(SV[-1][..., 2], .0003)
save['strands'] = np.stack(SV); save['strand_keep'] = np.stack([np.cos(q[4]) > -.62 for q in ST]); log('strands', save['strands'].shape)
# loose things: tubes (path, radius, kind)
tubes = []
def tube(p, r, kind, sides): tubes.append((np.asarray(p, float), np.asarray(r, float)*np.ones(len(p)), kind, sides))
g = np.random.default_rng(90)
for k in range(3):                                    # yarns of the frayed end
    c, t_, e, b_, al = ST[k]
    for y in range(NY+22):
        if y < NY: aa = al[-1, 0]+(y)/NY*tau; rad = rs*.80
        else: aa = g.uniform(0, tau); rad = rs*.45*math.sqrt(g.uniform(0, 1))
        out = math.cos(aa)*e[-1]+math.sin(aa)*b_[-1]; back = g.integers(4, 16); p = [c[-back]+(math.cos(al[-back, 0]+y/NY*tau)*e[-back]+math.sin(al[-back, 0]+y/NY*tau)*b_[-back])*rad*(1 if y < NY else .5)]; d = t_[-1]+out*g.uniform(.12, .5)+g.normal(0, .09, 3); d /= np.linalg.norm(d); ln = g.uniform(.035, .105)*(.6 if g.random() < .25 else 1); m = 16; bend = g.normal(0, .07, 3); kx, ky = g.normal(0, 1, 3), g.uniform(0, 6)
        for i in range(m): d = d+bend+g.normal(0, .045, 3)+kx*.08*math.sin(ky+i*ln/m*tau/.021); d[2] -= .07; d /= np.linalg.norm(d); q = p[-1]+d*ln/m; q[2] = max(q[2], .0013+.0009*(y % 5)); p.append(q)
        pp = np.array(p); tube(pp, np.linspace(1, .35, m+1)*g.uniform(.0010, .0015), 'yarn', 6)
        for _ in range(26):                           # its own fibres, a small brush
            i = min(m, int(m*g.beta(3, 1))+1); d2 = pp[i]-pp[i-1]; d2 = d2/np.linalg.norm(d2)+g.normal(0, .35, 3); w = [pp[i]]
            for _ in range(6): d2 = d2/np.linalg.norm(d2)+g.normal(0, .2, 3); w.append(w[-1]+d2/np.linalg.norm(d2)*g.uniform(.002, .005)); w[-1][2] = max(w[-1][2], .0003)
            tube(w, np.linspace(.00013, .00005, 7), 'hair', 3)
for turn in range(1):                                  # the other end is whipped with twine
    w0, n_ = .012, 17; a = np.linspace(0, tau*n_, n_*26); sw = w0+a/tau*.0023; j = np.clip(np.searchsorted(s, sw), 0, ns-1); rw = RR*(.965+.022*np.cos(3*(a-tau*sw/LAY)))+.0009; p = sp(sw)+(np.cos(a)[:, None]*N[j]+np.sin(a)[:, None]*B[j])*rw[:, None]; p[:, 2] = np.maximum(p[:, 2], .0011); tube(p, .00122, 'twine', 7)
for _ in range(5200):                                  # hemp is hairy
    k = g.integers(3); i = int(g.integers(6, ns-4)); c, t_, e, b_, al = ST[k]; aa = g.normal(0, .8); out = math.cos(aa)*e[i]+math.sin(aa)*b_[i]; p = [c[i]+out*rs*.93]; d = t_[i]*g.choice([-1, 1])*g.uniform(.5, 1.5)+out*g.uniform(.15, .9)+g.normal(0, .25, 3); ln = min(g.gamma(2.2, .0038), .03); m = 6; bend = g.normal(0, .22, 3)-out*.10
    for _ in range(m): d = d/np.linalg.norm(d)+bend; q = p[-1]+d/np.linalg.norm(d)*ln/m; q[2] = max(q[2], .0002); p.append(q)
    tube(p, np.linspace(1, .4, m+1)*g.uniform(.00005, .0001), 'hair', 3)
def sweep(p, r, sides):
    t_ = np.gradient(p, axis=0); t_ /= np.linalg.norm(t_, axis=1, keepdims=True)+1e-12; n_ = np.cross(t_[0], [.3, .5, .81]); n_ /= np.linalg.norm(n_); O = []
    for i in range(len(p)): n_ = n_-t_[i]*(n_@t_[i]); n_ /= np.linalg.norm(n_); b = np.cross(t_[i], n_); a = np.arange(sides+1)/sides*tau; O.append(p[i]+(np.cos(a)[:, None]*n_+np.sin(a)[:, None]*b)*r[i])
    return np.array(O)
for kind in ('yarn', 'twine', 'hair'):
    V_, F_, UV_ = [], [], []; o = 0
    for p, r, k, sd in tubes:
        if k != kind: continue
        q = sweep(p, r, sd); a, b = q.shape[:2]; i = (np.arange(a-1)[:, None]*b+np.arange(b-1)[None]).ravel()+o; V_.append(q.reshape(-1, 3)); F_.append(np.stack([i, i+1, i+b+1, i+b], -1)); uu = g.uniform(0, .8); vv = g.uniform(0, 1); ll = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; UV_.append(np.stack(np.broadcast_arrays((uu+ll*.9)[:, None] % 1.0 if kind != 'twine' else (uu+ll*.9)[:, None], ((20.1+.75*vv+np.arange(b)*(.012 if kind != 'twine' else .018))/21)[None]), -1).reshape(-1, 2)); o += a*b
    save[kind+'_v'] = np.concatenate(V_).astype(F); save[kind+'_f'] = np.concatenate(F_).astype(np.int32); save[kind+'_uv'] = np.concatenate(UV_).astype(F)
# ---------------------------------------------------------------- iron: a strap beaten round the head, its ends lapped and nailed
LA, LAP = -1.02, .30; na = 900; aa = np.linspace(0, tau+LAP, na); pa = LA+aa; rb = np.interp((pa+pi) % tau, (P+pi), seat, period=tau); over = ss(aa, tau-.10, tau+.03)*(TB+.0002); g = np.random.default_rng(70)
def sm(seed, cells, x): q = np.random.default_rng(seed).normal(0, 1, cells+4); return CubicSpline(np.arange(cells+4), q)(x*cells)
e1 = .0005*sm(1, 30, aa/7)+.0003*sm(2, 150, aa/7); e2 = .0005*sm(3, 30, aa/7)+.0003*sm(4, 150, aa/7); endcut = 1-.10*np.exp(-((aa-aa[-1])/.03)**2)-.08*np.exp(-(aa/.03)**2); h2 = WB/2; no = 22
dent = np.zeros((na, no)); zc = np.linspace(-1, 1, no)
for _ in range(210):
    a0, z0_, rd, dp = g.uniform(0, tau+LAP), g.uniform(-1, 1), g.uniform(.006, .012), g.uniform(.0002, .0007); dent -= dp*np.exp(-(((aa-a0)*.15)[:, None]**2+((zc-z0_)*h2)[None]**2)/rd**2)
sec = []
for j in range(no): edge = .0011*max(0, (abs(zc[j])-.82)/.18)**2; sec.append((zc[j], 1, edge, dent[:, j]))
SEC = np.array([[(rb+over+.0002+TB*sd-ed+dn) for (zc_, sd, ed, dn) in sec]]).squeeze().T; ZS = np.stack([ZB+zc_*h2*endcut+(e1 if zc_ < 0 else e2)*abs(zc_) for zc_, *_ in sec], -1)
inn_z = np.array([1, .96, 0, -.96, -1]); RI = np.stack([rb+over+.0002+(.0012 if abs(q) == 1 else 0) for q in inn_z], -1); ZI = np.stack([ZB+q*h2*endcut+(e1 if q < 0 else e2)*abs(q) for q in inn_z], -1)
RA = np.concatenate([SEC, RI, SEC[:, :1]], 1); ZA = np.concatenate([ZS, ZI, ZS[:, :1]], 1); save['band'] = np.stack([RA*np.cos(pa)[:, None], RA*np.sin(pa)[:, None], ZA], -1).astype(F)
l_ = np.r_[0, np.cumsum(np.hypot(np.diff(RA[200]), np.diff(ZA[200])))]; save['band_u'] = (aa/(tau+LAP)).astype(F); save['band_v'] = (l_/.128).astype(F)
NP = [LA+.10, LA+.155+.055, LA+1.35, LA+2.45, LA+3.55, LA+4.7, LA+5.6]; NV = []; nails = []
for i, p0 in enumerate(NP):                            # forged rose heads: a few flat hammer blows each
    lap = i < 2; r0 = float(np.interp((p0+pi) % tau, P+pi, seat, period=tau))+TB*(2 if lap else 1)+.0002; z0_ = ZB+(.009 if i == 0 else -.009 if i == 1 else g.uniform(-.004, .004)); nb = 72; nq = 26; ro = g.uniform(.0100, .0118); q = np.linspace(0, 1, nq); a = np.arange(nb+1)/nb*tau; m = 4 if i % 3 else 5; fa = np.arange(m)/m*tau+g.uniform(0, 1)+g.normal(0, .12, m); hh = g.uniform(.0060, .0076)
    wob_ = 1+.05*np.sin(2*a+g.uniform(0, 6))+.035*np.sin(5*a+g.uniform(0, 6)); xx = ro*q[:, None]*np.cos(a)*wob_; yy = ro*q[:, None]*np.sin(a)*wob_; h_ = np.min([hh*(1.02-.95*(xx*math.cos(u)+yy*math.sin(u))/ro*g.uniform(.9, 1.1))-.0002 for u in fa]+[np.full_like(xx, hh*.86)], 0)+.00022*np.sin(xx*900+i)*np.cos(yy*760+2*i); h_ = gaussian_filter(h_, (.5, .6), mode=('nearest', 'wrap')); h_[-1] = -.0009; h_[-2] = np.minimum(h_[-2], h_[-3])*.8
    er = np.array([math.cos(p0), math.sin(p0), 0]); et = np.array([-er[1], er[0], 0]); ez = np.array([0, 0, 1.]); NV.append(er*(r0-.0003)+xx[..., None]*et+(yy[..., None]+0)*ez+h_[..., None]*er+[0, 0, z0_]); nails.append((p0, z0_))
save['nails'] = np.array(NV).astype(F); save['nail_at'] = np.array(nails); save['HS'] = HS
# ---------------------------------------------------------------- the quay under it (only for the pictures)
np.savez(f'{OUT}/shape.npz', **save); log('shape saved')
if __name__ == '__main__' and len(sys.argv) > 4: exec(open(__file__.replace('shape.py', 'maps.py'), encoding='utf8').read())
