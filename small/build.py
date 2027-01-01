# Small birds from pictures: blender -b --python build.py -- <name> [nofilm] [norender]
# Body: closed loft on the side outline, one texture blended from every view. Wings: thin open shells cut from the top and
# underside pictures, plus a folded pair on the flank; bone scale switches between them. Pictures in ../beasts/beast-sm<name>/.
import bpy, bmesh, json, math, os, sys, struct
import numpy as np
from mathutils import Vector as V, Quaternion, Matrix

ARG = sys.argv[sys.argv.index('--')+1:]; NAME = ARG[0]
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = f'{ROOT}/beasts/beast-sm{NAME}'; OUT = f'{ROOT}/small/out'; os.makedirs(OUT, exist_ok=True)
B = json.load(open(f'{D}/brief.json')); OWL = NAME == 'owl'
bpy.ops.wm.read_factory_settings(use_empty=True)
SC = bpy.context.scene; SC.render.fps = 24

def load(n):
    im = bpy.data.images.load(f'{D}/source/{n}.png'); w, h = im.size
    a = np.empty(w*h*4, np.float32); im.pixels.foreach_get(a)
    return a.reshape(h, w, 4)[::-1].copy()
def samp(a, x, y):
    h, w = a.shape[:2]; x = np.clip(x, 0, w-1.001); y = np.clip(y, 0, h-1.001)
    i = x.astype(int); j = y.astype(int); fx = (x-i)[..., None]; fy = (y-j)[..., None]
    return (a[j, i]*(1-fx)+a[j, i+1]*fx)*(1-fy) + (a[j+1, i]*(1-fx)+a[j+1, i+1]*fx)*fy
def polymask(h, w, P, soft=0):
    yy, xx = np.mgrid[0:h, 0:w]; m = np.zeros((h, w), bool)
    for (x0, y0), (x1, y1) in zip(P, P[1:]+P[:1]):
        if y0 == y1: continue
        m ^= ((y0 > yy) != (y1 > yy)) & (xx < (x1-x0)*(yy-y0)/(y1-y0)+x0)
    m = m.astype(np.float32)
    for _ in range(soft):
        m = (m + np.roll(m, 2, 0) + np.roll(m, -2, 0) + np.roll(m, 2, 1) + np.roll(m, -2, 1))/5
    return m
def lin(c): return tuple(float((v/255)**2.2) for v in c)

# ---------- materials
def image(name, a):
    h, w = a.shape[:2]; im = bpy.data.images.new(name, w, h, alpha=True)
    im.pixels.foreach_set(np.ascontiguousarray(a[::-1], np.float32).ravel()); im.file_format = 'PNG'; im.pack(); return im
def mat(name, tex=None, col=None, rough=.65, cut=False, spec=.25):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree
    p = nt.nodes['Principled BSDF']; p.inputs['Roughness'].default_value = rough
    p.inputs['Specular IOR Level'].default_value = spec
    if col: p.inputs['Base Color'].default_value = (*lin(col), 1)
    if tex is not None:
        t = nt.nodes.new('ShaderNodeTexImage'); t.image = image(name, tex); t.extension = 'EXTEND'
        nt.links.new(t.outputs['Color'], p.inputs['Base Color'])
        if cut:
            r = nt.nodes.new('ShaderNodeMath'); r.operation = 'ROUND'
            nt.links.new(t.outputs['Alpha'], r.inputs[0]); nt.links.new(r.outputs[0], p.inputs['Alpha'])
    return m

PARTS = []
def mesh(name, verts, faces, uvs, mats, weights, fm=None, smooth=True):
    """uvs: per vertex (u, v from the top) ; weights: per vertex {bone: w}"""
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(map(float, v)) for v in verts], [], faces); me.update()
    for m in mats: me.materials.append(m)
    if fm: me.polygons.foreach_set('material_index', fm)
    if uvs is not None:
        L = me.uv_layers.new()
        for p in me.polygons:
            for li in p.loop_indices:
                u = uvs[me.loops[li].vertex_index]; L.data[li].uv = (float(u[0]), 1-float(u[1]))
    for p in me.polygons: p.use_smooth = smooth
    o = bpy.data.objects.new(name, me); SC.collection.objects.link(o)
    g = {}
    for i, w in enumerate(weights):
        for b, x in w.items():
            if x > .001: (g.get(b) or g.setdefault(b, o.vertex_groups.new(name=b))).add([i], float(x), 'REPLACE')
    PARTS.append(o); return o

# ---------- the side outline in metres
SIDE = load('right' if OWL else 'photo')
PR = np.array(B['pairs'], float)
fu, fv = B['foot']; fv += B.get('lift', 0 if OWL else .045)*B['length']/max(B['length'], 1e-9)*0; bu, bv = B['beak'][2]
end = (PR[0, :2]+PR[0, 2:])/2
K = B['length']/math.hypot(bu-end[0], bv-end[1])
fv += B.get('lift', 0)*math.hypot(bu-end[0], bv-end[1])
def S3(u, v, y=0.): return V(((u-fu)*K, y, (fv-v)*K))
def spline(P, n):
    P = np.vstack([2*P[0]-P[1], P, 2*P[-1]-P[-2]]); m = len(P)-3; out = []
    for t in np.linspace(0, m-1e-6, n):
        i = int(t); f = t-i; a, b, c, d = P[i:i+4]
        out.append(.5*(2*b+(c-a)*f+(2*a-5*b+4*c-d)*f*f+(3*b-3*c+d-a)*f**3))
    return np.array(out)
NS = 60
ST = spline(PR[B['taili']:], NS)
AX = (ST[:, [0, 2]].sum(1)/2 - fu)*K; AZ = (fv - ST[:, [1, 3]].sum(1)/2)*K
EX = (ST[:, 0]-ST[:, 2])/2*K; EZ = (ST[:, 3]-ST[:, 1])/2*K
H = np.hypot(EX, EZ); T = np.linspace(0, 1, NS)

F = B['front']
FRONT = load('front')
side_h = fv - PR[:, [1, 3]].min()
ff = side_h/(F['foot']-F['crown'])           # side pixels per front pixel
def smooth0(x, a, b):
    t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)
def extent(a, y):
    xs = np.where(a[int(np.clip(y, 0, a.shape[0]-1)), :, 3] > .5)[0]
    return (float(xs[0]), float(xs[-1])) if len(xs) else None
def rows(a):
    ys = np.where((a[:, :, 3] > .5).sum(1) > 2)[0]; return float(ys[0]), float(ys[-1])
if OWL:
    t0, b0 = rows(FRONT); W = []
    sv0, sv1 = rows(SIDE)
    for x, z in zip(AX, AZ):
        v = fv - z/K; y = t0 + (v-sv0)/(sv1-sv0)*(b0-t0)
        e = extent(FRONT, y) or (0, 2)
        W.append((e[1]-e[0])/2*(sv1-sv0)/(b0-t0)*K)
    W = np.minimum(np.array(W), H*1.15)
else:
    hb = H[T < .6].max(); hh = H[T > .75].max()
    rb = np.clip(F['belly']*ff*K/hb, .6, 1.5 if NAME == 'gull' else 1.2); rh = np.clip(F['head']*ff*K/hh, .45, 1.05)
    r = np.interp(T, [0, .15, .5, .62, .8, 1], [.75, rb, rb, (rb+rh)/2, rh, rh*.9])
    W = H*r
    wf_ = []
    for z in AZ:
        e_ = extent(FRONT, F['foot']-z/K/ff); wf_.append((e_[1]-e_[0])/2*ff*K if e_ else 0)
    wf_ = np.minimum(np.array(wf_), H*1.1)
    mx_ = np.where(wf_ > 0, smooth0(T, .52, .68), 0); W = W*(1-mx_)+wf_*mx_
W = np.convolve(np.pad(W, 2, 'edge'), np.ones(5)/5, 'valid')
if OWL: W *= np.interp(T, [0, .9, .97, 1], [1, 1, .85, .6])
if not OWL:
    rp = np.interp(T, [0, .05, .14], [.35, .65, 1]); W *= rp; H *= rp; EX *= rp; EZ *= rp
W[0] *= .5; H[0] *= .5; EX[0] *= .5; EZ[0] *= .5

# flight frame: the line tail -> head made level
ih = int(NS*.85)
TH = math.atan2(AZ[ih]-AZ[0], AX[ih]-AX[0])
ct, st = math.cos(TH), math.sin(TH)
def lvl(x, z): return x*ct+z*st, -x*st+z*ct
def unlvl(x, z): return x*ct-z*st, x*st+z*ct
xt = lvl(AX[0], AZ[0])[0]; xb = lvl((bu-fu)*K, (fv-bv)*K)[0]
def station(x):              # station whose level x is x
    lx = lvl(AX, AZ)[0]; return int(np.argmin(np.abs(lx-x)))

# ---------- surface grid and its one texture
TS = 768
def surf(t, phi):
    c = [np.interp(t, T, a) for a in (AX, AZ, EX, EZ, W)]
    return np.stack([c[0]+c[2]*np.cos(phi), c[4]*np.sin(phi), c[1]+c[3]*np.cos(phi)], -1)
tg, pg = np.meshgrid(np.linspace(0, 1, TS), np.linspace(0, 2*math.pi, TS), indexing='xy')
P = surf(tg, pg)
N = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
N /= np.linalg.norm(N, axis=2, keepdims=True)+1e-12
cen = np.stack([np.interp(tg, T, AX), 0*tg, np.interp(tg, T, AZ)], -1)
if ((N*(P-cen)).sum(2)).mean() < 0: N = -N
PX, PY, PZ = P[..., 0], P[..., 1], P[..., 2]
nx, ny, nz = N[..., 0], N[..., 1], N[..., 2]
sn = np.sin(pg)
def smooth(x, a, b):
    t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)
u = fu + PX/K; v = fv - PZ/K
cu = fu + cen[..., 0]/K; cv = fv - cen[..., 2]/K
u = cu + (u-cu)*.93; v = cv + (v-cv)*.93
side = samp(SIDE, u, v)[..., :3]
ABOVE = load('above')
if OWL:
    LEFT = load('left'); BACK = load('back')
    sv0, sv1 = rows(SIDE)
    def byrow(a, q):                      # q: -1..1 across the silhouette of the same height
        t0, b0 = rows(a); out = np.zeros(PX.shape+(3,))
        yy = t0 + np.clip((v-sv0)/(sv1-sv0), 0, 1)*(b0-t0)
        E = np.array([extent(a, y) or (0, 1) for y in range(a.shape[0])])
        yy = np.clip(yy, t0+16, b0-6); yi = yy.astype(int)
        mid = E[yi].sum(-1)/2; half = (E[yi, 1]-E[yi, 0])/2
        return samp(a, mid+q*half*.92, yy)[..., :3]
    E = np.array([extent(SIDE, y) or (0, 1) for y in range(SIDE.shape[0])])
    EL = np.array([extent(LEFT, y) or (0, 1) for y in range(LEFT.shape[0])])
    lt0, lb0 = rows(LEFT)
    ly = lt0 + np.clip((v-sv0)/(sv1-sv0), 0, 1)*(lb0-lt0)
    vi = np.clip(v.astype(int), int(sv0)+2, int(sv1)-2); li = np.clip(ly.astype(int), int(lt0)+2, int(lb0)-2)
    q = np.clip((u-E[vi, 0])/np.maximum(E[vi, 1]-E[vi, 0], 1), 0, 1)
    left = samp(LEFT, EL[li, 1]-q*(EL[li, 1]-EL[li, 0]), ly)[..., :3]
    sid = np.where((sn > 0)[..., None], left, side)
    front = byrow(FRONT, sn); back = byrow(BACK, -sn)
    A = B['above']; a_ = (lvl(PX, PZ)[0]-xt)/(xb-xt)
    ay = A['root'] + a_*(A['beak']-A['root']); hp = np.array(A['half'])
    top = samp(ABOVE, A['cx'] - sn*np.interp(ay, hp[:, 1] if False else [q_[1] for q_ in A['half']], [q_[0] for q_ in A['half']])*0 - sn*0, ay)[..., :3] if False else None
    # owl seen from above: half widths are given as (beak/tail line y, half width)
    hy = [p_[1] for p_ in A['half']]; hw = [p_[0] for p_ in A['half']]
    ws = np.abs(ny)**4 + .02
    headm = smooth(v, B['neck']+6, B['neck']-22)
    wf = 1.6*np.maximum(nx, 0)**4 + 9*smooth(nx, .15, .6)*headm
    wk = np.maximum(-nx, 0)**4
    hm_ = headm > .5; px0, px1 = PX[hm_].min(), PX[hm_].max(); wm_ = np.abs(PY[hm_]).max()
    crown = samp(ABOVE, A['cx'] - np.clip(PY/wm_, -1, 1)*62, 305-np.clip((PX-px0)/(px1-px0), 0, 1)*85)[..., :3]
    wc = 4*smooth(nz, .45, .9)*headm
    col = (sid*ws[..., None] + front*wf[..., None] + back*wk[..., None] + crown*wc[..., None]) / (ws+wf+wk+wc)[..., None]
else:
    BELOW = load('below')
    a_ = (lvl(PX, PZ)[0]-xt)/(xb-xt)
    def topbot(img, M, sign):
        yy = M['root'] + a_*(M['beak']-M['root'])
        hp = sorted(M['half'], key=lambda p_: p_[1]/1.25 if False else p_[1])
        return hp, yy
    def half_of(M, yy):
        # half entries are (y, half width) on the picture
        pts = sorted(M['half'])
        return np.interp(yy, [p_[0] for p_ in pts], [p_[1] for p_ in pts])
    vis = {}
    for key, img, sg in (('above', ABOVE, -1), ('below', BELOW, 1)):
        M = B[key]; yy = M['root'] + a_*(M['beak']-M['root'])
        if key == 'below':          # the flying neck is stretched: the underside ends at the breast
            yy = np.interp(a_, [0, .55, .78, 1], [M['root']]+M['knots'])
        yy = np.clip(yy, M['beak']+4, M['root'])
        vis[key] = samp(img, M['cx'] + sg*sn*half_of(M, yy)*.92, yy)[..., :3]
    fy_ = F['foot'] - PZ/K/ff; t0_, b0_ = rows(FRONT)
    fy_ = np.clip(fy_, t0_+12, b0_-4)
    E_ = np.array([extent(FRONT, y) or (F['cx']-2, F['cx']+2) for y in range(FRONT.shape[0])])
    hw_ = (E_[fy_.astype(int), 1]-E_[fy_.astype(int), 0])/2
    off_ = smooth(np.abs(PY/K/ff)/np.maximum(hw_, 1), .82, 1.0)
    front = samp(FRONT, F['cx'] + np.clip(PY/K/ff, -hw_*.93, hw_*.93), fy_)[..., :3]
    lnz = lvl(nx, nz)[1]
    foldm = polymask(SIDE.shape[0], SIDE.shape[1], B['fold'], soft=4)
    fm_ = samp(foldm[..., None], u, v)[..., 0]
    ws = np.abs(ny)**3 * (1 + smooth(tg, .68, .8)*2) * (1-fm_*.96) * B.get('sidew', 1)
    ws = ws + .04
    wt = (np.maximum(lnz, 0)**3 + .03*(lnz > 0)) * (1-smooth(tg, .66, .8))
    wb = (np.maximum(-lnz, 0)**3 + .03*(lnz <= 0)) * (1-smooth(tg, .8, .92))
    wf = 4*np.maximum(nx, 0)**2 * smooth(tg, .42, .62)
    wf = wf*(1-off_); fm2 = 1-(1-off_)*smooth(nx, .2, .7)*smooth(tg, .45, .65); wb = wb*fm2; wt = wt*(1-(1-fm2)*.7)
    paint = (vis['above']*wt[..., None]+vis['below']*wb[..., None]+front*wf[..., None])/(wt+wb+wf)[..., None]
    o = (ws > .25) & (wt+wb > .25)
    gain = np.clip(paint[o].mean(0)/np.maximum(side[o].mean(0), .02), .72, 1.3) if o.sum() > 100 else np.ones(3)
    SIDE[..., :3] = np.clip(SIDE[..., :3]*gain, 0, 1); side = np.clip(side*gain, 0, 1)
    col = (side*ws[..., None] + paint*(wt+wb+wf)[..., None]) / (ws+wt+wb+wf)[..., None]
atlas = np.ones((TS, TS, 4), np.float32); atlas[..., :3] = col
body_mat = mat('body', atlas, rough=.78, spec=.12)

def neckw(t):
    return float(smooth(np.array(t), .62, .76))
def loft(name, i0, i1, bone_of, grow=1.):
    n, m = i1-i0+1, 40
    vs, uv, wt = [], [], []
    for i in range(i0, i1+1):
        for j in range(m+1):
            p = surf(T[i], 2*math.pi*j/m); c = np.array((AX[i], 0, AZ[i]))
            vs.append(c+(p-c)*grow); uv.append((T[i], 1-j/m)); wt.append(bone_of(T[i]))
    # the texture rows run with phi downwards in the array, so v = j/m from the top
    uv = [(a, 1-b) for a, b in uv]
    faces = []
    for i in range(n-1):
        for j in range(m):
            a = i*(m+1)+j; faces.append((a, a+1, a+m+2, a+m+1))
    for i, sgn in ((i0, -1), (i1, 1)):
        k = i-i0; d = V((AX[min(i+1, NS-1)]-AX[max(i-1, 0)], 0, AZ[min(i+1, NS-1)]-AZ[max(i-1, 0)])).normalized()
        c = V((AX[i], 0, AZ[i])) + d*sgn*float(min(H[i], W[i]))*(.35)
        ci = len(vs); vs.append(c); uv.append((T[i], .25)); wt.append(bone_of(T[i]))
        for j in range(m):
            a = k*(m+1)+j; faces.append((a+1, a, ci) if sgn < 0 else (a, a+1, ci))
    o = mesh(name, vs, faces, uv, [body_mat], wt)
    bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(o.data); bm.free(); return o
if OWL:
    neck_z = (fv-B['neck'])*K
    ni = int(np.argmin(np.abs(AZ-neck_z)))
    loft('body', 0, min(ni+7, NS-1), lambda t: {'body': 1})
    loft('head', max(ni-3, 0), NS-1, lambda t: {'head': 1}, 1.008)
else:
    loft('body', 0, NS-1, lambda t: {'head': neckw(t), 'body': 1-neckw(t)})

cloud = P[::4, ::4].reshape(-1, 3)
def halfw(x, z, rad):
    d = np.hypot(cloud[:, 0]-x, cloud[:, 2]-z); m = d < rad
    if m.any(): return float(np.abs(cloud[m, 1]).max())
    i = int(np.argmin(d)); return float(np.abs(cloud[i, 1]))*.4+float(W.max())*.12

# ---------- eyes: real balls
def ball(name, c, out, r, bone):
    out = out.normalized(); q = V((0, 0, 1)).rotation_difference(out)
    ring = B['iris']; big = .62 if OWL or NAME in ('gull', 'dove') else .75
    mats = [mat(name+'p', col=(8, 7, 7), rough=.04, spec=.8), mat(name+'i', col=ring, rough=.06, spec=.7), mat(name+'r', col=(30, 22, 18), rough=.15)]
    pr = .55 if OWL or NAME in ('gull', 'dove') else .8
    vs, fs, fm = [c+out*r], [], []
    na, nb = 14, 24; angs = [math.pi*.8*(i+1)/na for i in range(na)]
    for a in angs:
        for j in range(nb):
            b = 2*math.pi*j/nb
            vs.append(c+q @ V((math.sin(a)*math.cos(b), math.sin(a)*math.sin(b), math.cos(a)))*r)
    def which(a): return 0 if a < big*1.35*pr else 1 if a < big*1.4 else 2
    for j in range(nb): fs.append((0, 1+j, 1+(j+1) % nb)); fm.append(which(angs[0]*.5))
    for i in range(na-1):
        for j in range(nb):
            a = 1+i*nb+j; b = 1+i*nb+(j+1) % nb; fs.append((a, a+nb, b+nb, b)); fm.append(which((angs[i]+angs[i+1])/2))
    mesh(name, vs, fs, None, mats, [{bone: 1}]*len(vs), fm)
eu, ev, er = B['eye']; r = er*K
for sd, s in ((1, 'L'), (-1, 'R')):
    if OWL:
        ex = (F['eyes'][1][0]-F['eyes'][0][0])/2*ff*K
        z = (fv-ev)*K
        m = (np.abs(cloud[:, 1]-sd*ex) < r) & (np.abs(cloud[:, 2]-z) < r)
        x = float(cloud[m, 0].max()) if m.any() else (eu-fu)*K
        r = F['eyes'][0][2]*ff*K*.95
        ball('eye'+s, V((x-r*.3, sd*ex, z)), V((1, sd*.22, 0)), r, 'head')
    else:
        p = S3(eu, ev)
        y = halfw(p.x, p.z, r*.9)*1.025
        ball('eye'+s, V((p.x, sd*(y-r*.78), p.z)), V((.18, sd, .05)), r, 'head')

# ---------- beak, its own shape, painted from the side picture
beak_mat = mat('beak', col=B['beakc'], rough=.32, spec=.5)
def beak():
    (au, av), (cu_, cv_), (tu, tv) = B['beak']
    hk = {'gull': .16, 'owl': .5, 'dove': .08}.get(NAME, .04)
    top, low, tip = np.array((au, av), float), np.array((cu_, cv_), float), np.array((tu, tv), float)
    base = (top+low)/2; L = tip-base; L /= np.linalg.norm(L); up = np.array((L[1], -L[0]))
    if up[1] > 0: up = -up
    hh = np.linalg.norm(top-low)/2*.92
    if 'beak' in F: ww = (F['beak'][2]-F['beak'][0])/2*ff*.5
    else: ww = hh*.7
    ww = min(ww, hh*.85)
    SH, SW = SIDE.shape[:2]
    for name, sg, reach in (('upper', 1, 1.0), ('lower', -1, .86)):
        vs, uv, fs = [], [], []; n, m = 10, 10
        start = base - (tip-base)*.18
        end_ = start+(tip-start)*reach
        for i in range(n+1):
            t = i/n; c = start+(end_-start)*t
            h = hh*(1-t**1.6)*(1 if sg > 0 else .6)+.4; w = ww*(1-t**1.3)+.4
            drop = hk*hh*2.2*t**3 if sg > 0 else hk*hh*.8*t**3
            c = c - up*drop
            for j in range(m+1):
                a = math.pi*j/m
                off = up*sg*(math.sin(a)*h - (.04*hh if sg < 0 else 0))
                q = c+off; y = math.cos(a)*w
                p = S3(q[0], q[1], y*K)
                vs.append(p)
                s = c+up*sg*math.sin(a)*h*.7
                uv.append((s[0]/SW, s[1]/SH))
        for i in range(n):
            for j in range(m):
                a = i*(m+1)+j; f_ = (a, a+1, a+m+2, a+m+1); fs.append(f_ if sg < 0 else f_[::-1])
            a = i*(m+1); b = a+m; f_ = (a, a+m+1, b+m+1, b); fs.append(f_ if sg < 0 else f_[::-1])
        mesh('beak_'+name, vs, fs, None, [beak_mat], [{'head': 1}]*len(vs))
beak()

# ---------- ear tufts
if OWL:
    tm_ = mat('tuft', col=(104, 78, 55), rough=.8); zc = float(PZ.max()); L0 = B['length']
    ex_ = (F['eyes'][1][0]-F['eyes'][0][0])/2*ff*K
    for sd in (1, -1):
        zz = zc - L0*.09; m_ = (np.abs(PZ-zz) < L0*.02) & (np.abs(PY-sd*ex_*1.1) < L0*.03) & (nx > 0)
        xx_ = (float(PX[m_].max()) if m_.any() else 0)-L0*.035
        base = V((xx_, sd*ex_*1.15, zz)); tip = V((xx_-L0*.01, sd*ex_*1.6, zc+L0*.012))
        mesh(f'tuft{sd}', [base+V((L0*.04, -L0*.035, 0)), base+V((-L0*.035, -L0*.035, 0)), base+V((-L0*.035, L0*.035, 0)), base+V((L0*.04, L0*.035, 0)), tip],
             [(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)], None, [tm_], [{'head': 1}]*5)

# ---------- legs and feet
leg_mat = mat('leg', col=B['legc'], rough=.55); claw_mat = mat('claw', col=(45, 36, 30), rough=.3)
def tube(name, pts, radii, m, bone, sides=8):
    vs, fs = [], []
    for i, (p, r_) in enumerate(zip(pts, radii)):
        d = (pts[min(i+1, len(pts)-1)]-pts[max(i-1, 0)]).normalized()
        a = d.orthogonal().normalized(); b = d.cross(a)
        for j in range(sides):
            an = 2*math.pi*j/sides; vs.append(p+(a*math.cos(an)+b*math.sin(an))*r_)
    for i in range(len(pts)-1):
        for j in range(sides):
            a = i*sides+j; b = i*sides+(j+1) % sides; fs.append((a, b, b+sides, a+sides))
    fs.append(tuple(range(sides))[::-1]); fs.append(tuple(range((len(pts)-1)*sides, len(pts)*sides)))
    o = mesh(name, vs, fs, None, [m], [{bone: 1}]*len(vs))
    bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free()
legw = 2*B['spread']*1.25*ff*K; lr = B['legr']*K*B.get('legx', 1); toe = B['toe']*K
HIP = S3(*B['hip']); FOOT = S3(*B['foot']); FOOT.z = lr*.8
for sd, s in ((1, 'L'), (-1, 'R')):
    y = V((0, sd*legw*.5, 0)); bone = 'leg'+s
    hip = V((HIP.x, 0, max(HIP.z, FOOT.z+lr*4)))+y*.9; foot = FOOT+y
    knee = hip.lerp(foot, .5)+V((-toe*.18, 0, 0))
    tube('tarsus'+s, [hip+V((0, 0, lr*2)), hip.lerp(knee, .6), knee, foot], [lr*1.5, lr*1.1, lr*.95, lr*.9], leg_mat, bone)
    tips = []
    for k, (ang, ln) in enumerate(((0, 1), (.55, .85), (-.55, .85), (math.pi, .6))):
        ang *= 1
        d = V((math.cos(ang), math.sin(ang), 0)); a = foot+d*toe*ln*.35+V((0, 0, lr*.25)); b = foot+d*toe*ln*.75
        b.z = lr*.55; c = foot+d*toe*ln; c.z = lr*.45
        tube(f'toe{k}{s}', [foot, a, b, c], [lr*.85, lr*.7, lr*.55, lr*.4], leg_mat, bone, 6)
        tube(f'claw{k}{s}', [c, c+d*toe*.1+V((0, 0, -lr*.1)), c+d*toe*.17+V((0, 0, -lr*.35))], [lr*.34, lr*.22, lr*.04], claw_mat, bone, 6)
        tips.append(c)
    if NAME == 'gull':
        vs = [foot, tips[1], tips[0], tips[2]]
        mesh('web'+s, vs, [(0, 2, 1), (0, 3, 2)], None, [leg_mat], [{bone: 1}]*4, smooth=False)

# ---------- wings and tail: shells cut out of the pictures
A = B['above']
hp = sorted(A['half'])
half_pic = max(p_[1] for p_ in hp)
fl_len = xb-xt
s_px = fl_len/abs(A['root']-A['beak'])          # metres per picture pixel
def cutout(img, poly):
    m = polymask(img.shape[0], img.shape[1], poly)
    a = img[..., 3]*m
    ys, xs = np.where(a > .5)
    x0, x1, y0, y1 = xs.min()-2, xs.max()+3, ys.min()-2, ys.max()+3
    return (x0, y0, x1, y1), a
def warp_below(box, alpha_a, img_b, poly, axis):
    """the underside picture stretched into the outline of the top picture (column by column)"""
    x0, y0, x1, y1 = box
    (bx0, by0, bx1, by1), ab = cutout(img_b, poly)
    out = np.zeros((y1-y0, x1-x0, 3), np.float32)
    for x in range(x0, x1):
        f = (x-x0)/max(x1-x0-1, 1)
        xbb = int(round(bx0+2+f*(bx1-bx0-5)))
        ya = np.where(alpha_a[y0:y1, x] > .5)[0]; yb = np.where(ab[:, xbb] > .5)[0]
        if len(yb) == 0: yb = np.array([by0, by1])
        if len(ya) == 0: ya = np.array([0, y1-y0-1])
        yy = np.interp(np.arange(y1-y0), [ya[0], ya[-1]], [yb[0]+1, yb[-1]-1])
        out[:, x-x0] = samp(img_b, np.full(y1-y0, float(xbb)), yy)[:, :3]
    return out
def sheets(kind, poly, below_poly):
    box, a = cutout(ABOVE, poly); x0, y0, x1, y1 = box
    up = ABOVE[y0:y1, x0:x1].copy(); up[..., 3] = a[y0:y1, x0:x1]
    lo = up.copy()
    if OWL:
        lo[..., :3] = up[..., :3]*.5+np.array(lin((230, 214, 186)))**(1/2.2)*.5
    else:
        M = B['below']; mir = samp(BELOW, 2*M['cx']-np.mgrid[0:BELOW.shape[0], 0:BELOW.shape[1]][1].astype(float), np.mgrid[0:BELOW.shape[0], 0:BELOW.shape[1]][0].astype(float))
        lo[..., :3] = warp_below(box, a, mir, below_poly, 0)
    return box, up, lo, mat(kind+'_top', up, rough=.6, cut=True, spec=.2), mat(kind+'_under', lo, rough=.7, cut=True, spec=.15)
def grid_mesh(name, box, alpha, nu, nv, place, mats, weight, mirror):
    x0, y0, x1, y1 = box
    xs = np.linspace(x0, x1, nu+1); ys = np.linspace(y0, y1, nv+1)
    keep = []
    for i in range(nu):
        for j in range(nv):
            blk = alpha[int(ys[j]-y0):int(ys[j+1]-y0)+1, int(xs[i]-x0):int(xs[i+1]-x0)+1]
            if blk.size and blk.max() > .5: keep.append((i, j))
    for layer, sg in ((0, 1), (1, -1)):
        idx, vs, uv, wt, fs = {}, [], [], [], []
        def vid(i, j):
            if (i, j) not in idx:
                x, y = xs[i], ys[j]; p = place(x, y, sg)
                if mirror: p = V((p.x, -p.y, p.z))
                idx[(i, j)] = len(vs); vs.append(p); uv.append(((x-x0)/(x1-x0), (y-y0)/(y1-y0))); wt.append(weight(x, y))
            return idx[(i, j)]
        for i, j in keep:
            q = (vid(i, j), vid(i+1, j), vid(i+1, j+1), vid(i, j+1))
            # picture x grows towards the body on the left wing: corners run so that the top looks up
            if (sg > 0) != (not mirror): q = q[::-1]
            fs.append(q)
        mesh(name+('_t' if sg > 0 else '_u'), vs, fs, uv, [mats[layer]], wt)

wbox, wup, wlo, wm, wmu = sheets('wing', A['wing'], None if OWL else B['below']['wing'])
x0, y0, x1, y1 = wbox
walpha = wup[..., 3]
inner = np.where(walpha[:, -int((x1-x0)*.14):].max(1) > .5)[0]
yle, yte = y0+inner[0], y0+inner[-1]
chord = (yte-yle)*s_px
sh_i = station(xt+(A['root']-(yle+yte)/2)*s_px)
zsh = lvl(AX[sh_i], AZ[sh_i])[1]+H[sh_i]*.45
Wmax = float(W[sh_i])
yoff = -Wmax*.15
SPAN_PX = x1-x0
def wing_place(x, y, sg):
    uf = (x1-x)/SPAN_PX
    col = walpha[:, int(np.clip(x-x0, 0, x1-x0-1))]; ys_ = np.where(col > .5)[0]
    a0, a1 = (y0+ys_[0], y0+ys_[-1]) if len(ys_) else (y0, y1)
    vf = float(np.clip((y-a0)/max(a1-a0, 1), 0, 1))
    xl = xt+(A['root']-y)*s_px
    yl = (A['cx']-x)*s_px + yoff*max(0, 1-uf*1.5)
    z = zsh + chord*(.16*math.sin(math.pi*min(vf*1.15, 1)))*(1-.75*uf) - chord*.04*vf
    thick = chord*.05*max(0, 1-uf)**1.5*math.sin(math.pi*min(vf*1.4+.08, 1)) + chord*.006
    z += sg*thick
    X, Z = unlvl(xl, z)
    return V((X, yl, Z))
UF = (.26, .52)
def wing_weight(side_):
    def f(x, y):
        uf = (x1-x)/SPAN_PX
        a = float(smooth(np.array(uf), UF[0]-.09, UF[0]+.09)); b = float(smooth(np.array(uf), UF[1]-.09, UF[1]+.09))
        return {f'wing{side_}1': 1-a, f'wing{side_}2': a*(1-b), f'wing{side_}3': a*b}
    return f
for s, mir in (('L', False), ('R', True)):
    grid_mesh('wing'+s, wbox, walpha, 30, 14, wing_place, [wm, wmu], wing_weight(s), mir)
def joint(uf):
    x = x1-uf*SPAN_PX
    col = walpha[:, int(np.clip(x-x0, 0, x1-x0-1))]; ys_ = np.where(col > .5)[0]
    y = y0+ys_[0]+(ys_[-1]-ys_[0])*.18 if len(ys_) else yle
    p = wing_place(x, y, 0); return p
J = [joint(.02), joint(UF[0]), joint(UF[1])]

tbox, tup, tlo, tm, tmu = sheets('tail', A['tail'], None if OWL else B['below']['tail'])
troot = tbox[1]
zt = lvl(AX[0], AZ[0])[1]+H[0]*.2
def tail_place(x, y, sg):
    xl = xt+(A['root']-y)*s_px + fl_len*.06
    yl = (A['cx']-x)*s_px
    z = zt - abs(yl)*.12 + sg*fl_len*.004 + max(0, y-A['root'])*0
    if y < A['root']: z = zt-(A['root']-y)*s_px*.1
    X, Z = unlvl(xl, z)
    return V((X, yl, Z))
grid_mesh('tail', tbox, tup[..., 3], 14, 10, tail_place, [tm, tmu], lambda x, y: {'tail': 1}, False)

# ---------- the folded pair, lying on the flanks
def folded(s, sd, img, mapx):
    pts = B['fold']
    m = polymask(SIDE.shape[0], SIDE.shape[1], pts, soft=1)
    xs_ = [p_[0] for p_ in pts]; ys_ = [p_[1] for p_ in pts]
    bx0, bx1, by0, by1 = int(min(xs_)-2), int(max(xs_)+2), int(min(ys_)-2), int(max(ys_)+2)
    bx0, by0 = max(bx0, 0), max(by0, 0); bx1 = min(bx1, SIDE.shape[1]-1); by1 = min(by1, SIDE.shape[0]-1)
    yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(float)
    sx, sy = mapx(xx, yy)
    crop = samp(img, sx, sy).astype(np.float32); crop[..., 3] *= m[by0:by1, bx0:bx1]
    fmat = mat('fold'+s, crop, rough=.7, cut=True, spec=.15)
    nu, nv = 28, 16
    gx = np.linspace(bx0, bx1, nu+1); gy = np.linspace(by0, by1, nv+1)
    Y = np.array([[halfw((x-fu)*K, (fv-y)*K, (by1-by0)*K*.07) for x in gx] for y in gy])
    for _ in range(4):
        pad = np.pad(Y, 1, 'edge'); Y = (pad[1:-1, 1:-1]*2+pad[:-2, 1:-1]+pad[2:, 1:-1]+pad[1:-1, :-2]+pad[1:-1, 2:])/6
    vs = [S3(x, y, sd*(Y[j, i]*1.035+B['length']*.006+B['length']*.004*(1-i/nu))) for j, y in enumerate(gy) for i, x in enumerate(gx)]
    uv = [((x-bx0)/(bx1-bx0), (y-by0)/(by1-by0)) for y in gy for x in gx]
    fs = []
    for j in range(nv):
        for i in range(nu):
            blk = m[int(gy[j]):int(gy[j+1])+1, int(gx[i]):int(gx[i+1])+1]
            if blk.max() > .5:
                a = j*(nu+1)+i; q = (a, a+nu+1, a+nu+2, a+1); fs.append(q if sd < 0 else q[::-1])
    mesh('folded'+s, vs, fs, uv, [fmat], [{'fold'+s: 1}]*len(vs))
for s, sd in (('L', 1), ('R', -1)):
    if OWL and sd > 0:
        def mapl(xx, yy):
            vi_ = np.clip(yy.astype(int), int(sv0)+2, int(sv1)-2)
            ly_ = lt0 + np.clip((yy-sv0)/(sv1-sv0), 0, 1)*(lb0-lt0); li_ = np.clip(ly_.astype(int), int(lt0)+2, int(lb0)-2)
            q_ = np.clip((xx-E[vi_, 0])/np.maximum(E[vi_, 1]-E[vi_, 0], 1), 0, 1)
            return EL[li_, 1]-q_*(EL[li_, 1]-EL[li_, 0]), ly_
        folded(s, sd, LEFT, mapl)
    else:
        folded(s, sd, SIDE, lambda xx, yy: (xx, yy))

# ---------- bones
arm = bpy.data.armatures.new(NAME+'_rig'); AO = bpy.data.objects.new(NAME+'_rig', arm); SC.collection.objects.link(AO)
bpy.context.view_layer.objects.active = AO; bpy.ops.object.mode_set(mode='EDIT')
up_ = V((0, 0, B['length']*.15))
def bone(n, head, parent):
    b = arm.edit_bones.new(n); b.head = head; b.tail = V(head)+up_
    if parent: b.parent = arm.edit_bones[parent]
mid_i = int(NS*.4); neck_i = int(NS*.66)
bone('root', V((0, 0, 0)), None)
bone('body', V((AX[mid_i], 0, AZ[mid_i])), 'root')
bone('head', V((AX[ni], 0, AZ[ni])) if OWL else V((AX[neck_i], 0, AZ[neck_i]-H[neck_i]*.2)), 'body')
bone('tail', V((AX[2], 0, AZ[2])), 'body')
for s, sd in (('L', 1), ('R', -1)):
    par = 'body'
    for k in (1, 2, 3):
        p = J[k-1]; bone(f'wing{s}{k}', V((p.x, sd*p.y, p.z)), par); par = f'wing{s}{k}'
    bone('fold'+s, V((AX[mid_i], sd*W[mid_i], AZ[mid_i])), 'body')
    bone('leg'+s, V((HIP.x, sd*legw*.5, HIP.z)), 'body')
bpy.ops.object.mode_set(mode='OBJECT')
for o in PARTS:
    o.parent = AO; md = o.modifiers.new('a', 'ARMATURE'); md.object = AO
for pb in AO.pose.bones: pb.rotation_mode = 'QUATERNION'

# ---------- poses
X, Y, Z = V((1, 0, 0)), V((0, 1, 0)), V((0, 0, 1))
FWD = V((ct, 0, st)); UP = V((-st, 0, ct))
def Q(axis, a): return Quaternion(axis, a)
BEAT, AMP = {'sparrow': (6, .95), 'swallow': (7, .85), 'dove': (8, 1.0), 'gull': (18, .55), 'owl': (10, .8)}[NAME]
L_ = B['length']
def pose(fly=0., open_=None, ph=None, amp=1., glide=0., pitch=0., hp=0., hy=0., tail=None, lift=(0, 0, 0), legs=None, crouch=0., dihedral=0.):
    """fly 0..1 body level ; ph: wing beat 0..1 ; open_: wings open (else folded)"""
    if open_ is None: open_ = fly > .25
    R = {n: (Quaternion(), V((0, 0, 0)), (1, 1, 1)) for n in AO.pose.bones.keys()}
    R['root'] = (Quaternion(), V(lift), (1, 1, 1))
    R['body'] = (Q(Y, TH*fly+pitch), V((0, 0, -crouch*L_*.08+fly*0)), (1, 1, 1))
    R['head'] = (Q(Z, hy) @ Q(Y, -TH*fly*.8+hp), V((0, 0, 0)), (1, 1, 1))
    tw = (1 if open_ else .42) if tail is None else tail
    R['tail'] = (Q(Y, (0 if OWL else .12)*(1-fly)), V((0, 0, 0)), ('w', tw, 1 if fly > .25 else .84))
    lg = fly if legs is None else legs
    R['legL'] = R['legR'] = (Q(Y, 1.35*lg-pitch*(1-fly)), V((0, 0, L_*.07*lg+crouch*L_*.06)), (1-.5*lg,)*3)
    a = e = w = sw = 0.
    if ph is not None:
        c = 2*math.pi*ph
        a = AMP*amp*math.sin(c)+.12; e = AMP*amp*.4*math.sin(c-.9); w = AMP*amp*.55*math.sin(c-1.6)
        sw = .55*amp*max(0, math.cos(c))
    for s, sd in (('L', 1), ('R', -1)):
        R[f'wing{s}1'] = (Q(FWD, sd*(a+dihedral+glide*.1)) @ Q(UP, sd*sw*.25), V((0, 0, 0)), (1, 1, 1) if open_ else (.001,)*3)
        R[f'wing{s}2'] = (Q(FWD, sd*(e+glide*.02)) @ Q(UP, -sd*sw*.35), V((0, 0, 0)), (1, 1, 1))
        R[f'wing{s}3'] = (Q(FWD, sd*(w-glide*.14)) @ Q(UP, sd*(sw*.9+glide*.12)), V((0, 0, 0)), (1, 1, 1))
        R['fold'+s] = (Quaternion(), V((0, 0, 0)), (.001,)*3 if open_ else (1, 1, 1))
    return R
def apply(R, frame=None):
    for n, (q, d, s) in R.items():
        pb = AO.pose.bones[n]; m = pb.bone.matrix_local.to_quaternion()
        pb.rotation_quaternion = m.inverted() @ q @ m
        pb.location = m.inverted() @ d
        if s[0] == 'w':      # the fan: narrow the axis of the bone that lies along the world's Y
            mm = pb.bone.matrix_local.to_3x3(); k = max(range(3), key=lambda i: abs(mm.col[i].y))
            j = max(range(3), key=lambda i: abs(mm.col[i].x))
            w_, l_ = s[1], s[2]; s = [1, 1, 1]; s[k] = w_; s[j] = l_
        pb.scale = s
        if frame is not None:
            for path in ('rotation_quaternion', 'location', 'scale'): pb.keyframe_insert(path, frame=frame)
def keys(t, K_):
    i = max(j for j, k in enumerate(K_) if k[0] <= t); a = K_[i]; b = K_[min(i+1, len(K_)-1)]
    f = 0 if b[0] == a[0] else min(1, (t-a[0])/min(b[0]-a[0], 2.5))   # quick jerk, then still
    return [a[k]+(b[k]-a[k])*f if False else (K_[i-1][k] if i else a[k])*(1-f)+a[k]*f for k in range(1, len(a))]
def stand(f):
    hy, hp = keys(f, [(0, 0, 0), (9, .5, 0), (20, .45, -.18), (33, -.55, .1), (45, -.5, -.05), (56, .1, .15), (66, 0, 0), (72, 0, 0)])
    return pose(hy=hy, hp=hp)
def peck(f):
    d = [float(np.interp(f, [0, 5, 9, 12, 15, 19, 22, 30, 36], [0, 0, 1, .7, 1, .6, 1, 0, 0]))][0]
    return pose(pitch=d*(.55+TH*.6), hp=d*.55, crouch=d*.4)
def look(f):
    far = 2.7 if OWL else .9
    hy = float(np.interp(f, [0, 8, 16, 30, 36, 46, 60, 64, 72], [0, 0, far, far, far*.9, -far, -far, 0, 0]))
    return pose(hy=hy, hp=-.06*math.sin(f*.2))
def takeoff(f):
    t = f/30
    c = float(np.interp(t, [0, .2, .35, 1], [0, 1, 0, 0])); fl = float(smooth(np.array(t), .25, .9))
    z = float(np.interp(t, [0, .25, .5, 1], [0, 0, 1.0, 3.2]))*L_
    x = float(np.interp(t, [0, .25, .5, 1], [0, 0, .6, 3.0]))*L_
    return pose(fly=fl*.85, open_=t > .22, ph=((f/max(BEAT, 6)) % 1) if t > .22 else None, amp=1.15, crouch=c, pitch=c*.25, lift=(x, 0, z), legs=fl)
FLAPS = BEAT*3
def flap(f):
    if NAME == 'sparrow':       # bounding: three beats, then wings shut
        n = FLAPS+7
        f %= n
        if f >= FLAPS:
            q = (f-FLAPS+.5)/7
            return pose(fly=1, open_=False, lift=(0, 0, L_*(.28*math.sin(math.pi*q)-.05)), tail=.5)
        return pose(fly=1, open_=True, ph=(f/BEAT) % 1, lift=(0, 0, -L_*.15*math.sin(math.pi*f/FLAPS)))
    return pose(fly=1, open_=True, ph=(f/BEAT) % 1, lift=(0, 0, -L_*.06*math.sin(2*math.pi*f/BEAT)))
def glide(f):
    return pose(fly=1, open_=True, glide=1, dihedral=.1+.04*math.sin(2*math.pi*f/48), lift=(0, 0, L_*.03*math.sin(2*math.pi*f/48)))
look_name = 'look' if NAME in ('owl', 'swallow') else 'peck'
CLIPS = [('stand', stand, 72), (look_name, look if look_name == 'look' else peck, 72 if look_name == 'look' else 36),
         ('takeoff', takeoff, 30), ('flap', flap, FLAPS+7 if NAME == 'sparrow' else BEAT), ('glide', glide, 48)]

# ---------- export, then read the file back
AO.animation_data_create()
for cname, fn, n in CLIPS:
    act = bpy.data.actions.new(cname); AO.animation_data.action = act
    for f in range(n+1): apply(fn(f), f)
    tr = AO.animation_data.nla_tracks.new(); tr.name = cname; tr.strips.new(cname, 0, act)
    AO.animation_data.action = None; tr.mute = True
for tr in AO.animation_data.nla_tracks: tr.mute = False
apply(pose())
glb = f'{OUT}/{NAME}.glb'
bpy.ops.export_scene.gltf(filepath=glb, export_format='GLB', export_animation_mode='NLA_TRACKS')
d = open(glb, 'rb').read(); n = struct.unpack('<I', d[12:16])[0]; J_ = json.loads(d[20:20+n])
info = dict(bytes=len(d), triangles=sum(len(p.vertices)-2 for o in PARTS for p in o.data.polygons),
            clips=[a.get('name') for a in J_.get('animations', [])], alpha={m['name']: m.get('alphaMode', 'OPAQUE') for m in J_['materials']},
            bones=[b.name for b in arm.bones], parts=len(J_.get('meshes', [])), tilt=round(math.degrees(TH)), span=round(2*max(abs(v.co.y) for o in PARTS if o.name.startswith('wing') for v in o.data.vertices), 3))
json.dump(info, open(f'{OUT}/{NAME}.json', 'w'))
print('INFO', json.dumps(info))
for tr in list(AO.animation_data.nla_tracks): AO.animation_data.nla_tracks.remove(tr)

# ---------- pictures
if 'norender' not in ARG:
    SC.render.engine = 'CYCLES'; SC.cycles.device = 'CPU'; SC.cycles.samples = 12; SC.cycles.transparent_max_bounces = 24
    SC.cycles.max_bounces = 4; SC.cycles.use_denoising = False
    SC.view_settings.view_transform = 'Standard'; SC.render.film_transparent = True
    SC.render.resolution_x, SC.render.resolution_y = 640, 360
    wo = bpy.data.worlds.new('w'); SC.world = wo; wo.use_nodes = True
    bg = wo.node_tree.nodes['Background']; bg.inputs['Color'].default_value = (1, 1, 1, 1); bg.inputs['Strength'].default_value = .72
    su = bpy.data.lights.new('s', 'SUN'); su.energy = 1.05; su.angle = .6
    so = bpy.data.objects.new('s', su); SC.collection.objects.link(so); so.rotation_euler = (math.radians(30), math.radians(25), 0)
    cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); SC.collection.objects.link(co); SC.camera = co
    def points():
        dg = bpy.context.evaluated_depsgraph_get(); pts = []
        for o in PARTS:
            e = o.evaluated_get(dg); me = e.to_mesh(); a = np.empty(len(me.vertices)*3, np.float32); me.vertices.foreach_get('co', a)
            pts.append(a.reshape(-1, 3)); e.to_mesh_clear()
        return np.vstack(pts)
    def shot(path, back):
        tmp = path+'.png'; SC.render.filepath = tmp; SC.render.image_settings.file_format = 'PNG'; SC.render.image_settings.color_mode = 'RGBA'
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(tmp); w, h = im.size; a = np.empty(w*h*4, np.float32); im.pixels.foreach_get(a); a = a.reshape(h, w, 4)
        a[..., :3] = a[..., :3]*a[..., 3:]+np.array(back, np.float32)/255*(1-a[..., 3:]); a[..., 3] = 1
        o = bpy.data.images.new('o', w, h, alpha=True); o.pixels.foreach_set(a.ravel()); o.filepath_raw = path; o.file_format = 'JPEG'; o.save()
        bpy.data.images.remove(o); bpy.data.images.remove(im); os.remove(tmp)
    def aim(direction, up, centre, dist):
        d = V(direction).normalized(); u_ = V(up)
        z = d; x = u_.cross(z).normalized(); y = z.cross(x)
        co.matrix_world = Matrix.Translation(V(centre)+d*dist) @ Matrix((x, y, z)).transposed().to_4x4()
    glide0 = dict(fly=1, open_=True, ph=None)
    for nm, dr, up, kw in (('front', (1, 0, 0), Z, {}), ('side', (0, -1, 0), Z, {}), ('back', (-1, 0, 0), Z, {}),
                          ('above', (0, 0, 1), X, glide0), ('below', (0, 0, -1), X, glide0), ('stand', (.75, -.65, .25), Z, {}),
                          ('fly', (.6, -.65, .45), Z, dict(fly=1, open_=True, ph=.25)), ('head', (.7, -.7, .15), Z, {})):
        if nm == 'back' and not OWL: continue
        apply(pose(**kw)); bpy.context.view_layer.update(); p = points()
        lo, hi = p.min(0), p.max(0); c = (lo+hi)/2
        d_ = V(dr).normalized(); xx = V(up).cross(d_).normalized(); yy = d_.cross(xx)
        px = p @ np.array(xx); py = p @ np.array(yy)
        c = V(c); c += xx*(float(px.max()+px.min())/2-c.dot(xx)) + yy*(float(py.max()+py.min())/2-c.dot(yy))
        cam.type = 'ORTHO'; cam.ortho_scale = max(float(np.ptp(px)), float(np.ptp(py))*16/9)*1.1
        if nm == 'head':
            c = S3(eu, ev); cam.ortho_scale = B['length']*(.75 if OWL else .55)
        aim(dr, up, c, 3); shot(f'{OUT}/{NAME}_{nm}.jpg', (31, 63, 208))
    if 'nofilm' not in ARG:
        os.makedirs(f'{OUT}/film_{NAME}', exist_ok=True)
        span = info['span']; cam.type = 'PERSP'; cam.lens = 115
        SC.cycles.samples = 8
        N_ = 72
        for f in range(N_):
            t = f/(N_-1)
            if NAME == 'gull': R = flap(f) if 24 <= f < 24+BEAT*1 else glide(f)
            elif NAME in ('swallow', 'owl', 'dove'): R = glide(f) if (f % 36) >= 24 else flap(f)
            else: R = flap(f)
            q, dd, s_ = R['root']
            swoop = -span*.5*math.sin(math.pi*t) if NAME == 'swallow' else 0
            pos = V((span*(-2.6+5.2*t), 0, swoop))
            R['root'] = (q, dd+pos, s_)
            apply(R); bpy.context.view_layer.update()
            mid = V((AX[mid_i], 0, AZ[mid_i]))
            aim((.35, -1, .12+.5*math.sin(math.pi*t)*(-1 if NAME == 'gull' else 1)), Z, mid+V((span*(-2.6+5.2*t)*.62, 0, 0)), span*4.6)
            shot(f'{OUT}/film_{NAME}/{f:03d}.jpg', (120, 165, 215))
print('DONE', NAME)
