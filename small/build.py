# build.py: small creatures whose pattern and outline are cut from CC0 photographs; code only gives shape, thickness, bones, movement.
# python build.py -- <name|meadow|shoal> [nofilm] [norender]   reads beasts/beast-sm<name>/, writes small/out/. Metres, +X forward, +Z up.
import bpy, sys, math, random, os, json
import numpy as np
from mathutils import Vector as V, Quaternion, Matrix
ARGS = sys.argv[sys.argv.index('--')+1:]; C = ARGS[0]; FILM = 'nofilm' not in ARGS; RENDER = 'norender' not in ARGS
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); OUT = HERE+'/out'; os.makedirs(OUT, exist_ok=True)
X, Y, Z = V((1,0,0)), V((0,1,0)), V((0,0,1))
bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; S.render.fps = 30

# ---------- pictures and materials ----------
def load(path):
    im = bpy.data.images.load(path); w, h = im.size
    a = np.empty(w*h*4, np.float32); im.pixels.foreach_get(a); bpy.data.images.remove(im); return a.reshape(h, w, 4)[::-1].copy()
def image(name, a, data=False):
    h, w = a.shape[:2]; im = bpy.data.images.new(name, w, h, alpha=True)
    if data: im.colorspace_settings.name = 'Non-Color'
    im.pixels.foreach_set(np.ascontiguousarray(np.clip(a[::-1], 0, 1), np.float32).ravel()); im.pack(); return im
def blur(a, r):
    for ax in (0, 1):
        c = np.cumsum(np.pad(a, [(r+1, r) if i == ax else (0, 0) for i in range(a.ndim)], mode='edge'), axis=ax, dtype=np.float64)
        n = a.shape[ax]; a = ((np.take(c, range(2*r+1, 2*r+1+n), ax) - np.take(c, range(n), ax))/(2*r+1)).astype(np.float32)
    return a
def normals(rgb, k):
    g = rgb[:,:,:3].mean(2); h = (blur(g, 1) - blur(g, 7))*k
    gy, gx = np.gradient(h); n = np.dstack([-gx, gy, np.ones_like(h)]); n /= np.linalg.norm(n, axis=2)[:,:,None]
    return np.dstack([n*.5+.5, np.ones_like(h)])
def mat(name, tex=None, col=(.5,.5,.5), rough=.5, metal=0., coat=0., alpha=False, glow=0., bump=None, cull=False):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; b = nt.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*col,1); b.inputs['Roughness'].default_value = rough; b.inputs['Metallic'].default_value = metal; b.inputs['Coat Weight'].default_value = coat
    if tex is not None:
        t = nt.nodes.new('ShaderNodeTexImage'); t.image = tex; t.extension = 'EXTEND'
        nt.links.new(t.outputs['Color'], b.inputs['Base Color'])
        if alpha: nt.links.new(t.outputs['Alpha'], b.inputs['Alpha'])
        if glow: nt.links.new(t.outputs['Color'], b.inputs['Emission Color']); b.inputs['Emission Strength'].default_value = glow
    if bump is not None:
        t = nt.nodes.new('ShaderNodeTexImage'); t.image = bump; n = nt.nodes.new('ShaderNodeNormalMap'); n.inputs['Strength'].default_value = .8
        nt.links.new(t.outputs['Color'], n.inputs['Color']); nt.links.new(n.outputs['Normal'], b.inputs['Normal'])
    m.use_backface_culling = cull
    return m

# ---------- meshes with bone weights ----------
class Creature:
    def __init__(s, name): s.name = name; s.parts = []; s.actions = {}
    def mesh(s, verts, faces, m, weights='root', uv=None, smooth=True):
        me = bpy.data.meshes.new(s.name); me.from_pydata([tuple(v) for v in verts], [], faces); me.update(); me.materials.append(m)
        lay = me.uv_layers.new(name='UVMap')
        if uv is not None:
            for l in me.loops: lay.data[l.index].uv = uv[l.vertex_index]
        for p in me.polygons: p.use_smooth = smooth
        o = bpy.data.objects.new(s.name+'_p', me); S.collection.objects.link(o); G = {}
        for i, v in enumerate(verts):
            for b, x in (weights(V(v)) if callable(weights) else {weights: 1.}).items(): G.setdefault(b, []).append((i, x))
        for b, L in G.items():
            g = o.vertex_groups.new(name=b)
            for i, x in L: g.add([i], x, 'REPLACE')
        s.parts.append(o); return o
    def loft(s, rings, m, w='root', uv=None, cap=True):
        n = len(rings[0]); verts = [v for r in rings for v in r]; faces = []
        for i in range(len(rings)-1):
            faces += [(i*n+k, (i+1)*n+k, (i+1)*n+(k+1)%n, i*n+(k+1)%n) for k in range(n)]
        if cap: faces += [tuple(range(n)), tuple(range((len(rings)-1)*n, len(rings)*n))[::-1]]
        return s.mesh(verts, faces, m, w, [uv(V(v)) for v in verts] if uv else None)
    def tube(s, path, radii, m, w='root', sides=5, uv=None):
        path = [V(p) for p in path]; rings = []
        for i, p in enumerate(path):
            d = (path[min(i+1, len(path)-1)] - path[max(i-1, 0)]).normalized(); a = d.orthogonal().normalized(); b = d.cross(a)
            rings.append([p + (a*math.cos(t) + b*math.sin(t))*radii[i] for t in (2*math.pi*k/sides for k in range(sides))])
        return s.loft(rings, m, w, uv)
    def ball(s, c, r, m, w='root', n=10, uv=None):
        c = V(c); r = V(r) if hasattr(r, '__len__') else V((r,r,r))
        rings = [[c + V((r.x*math.cos(math.pi*i/n), r.y*math.sin(math.pi*i/n)*math.cos(math.pi*k/n), r.z*math.sin(math.pi*i/n)*math.sin(math.pi*k/n))) for k in range(2*n)] for i in range(n+1)]
        return s.loft(rings, m, w, uv, cap=False)
    def finish(s, bones):
        a = bpy.data.armatures.new(s.name); s.arm = bpy.data.objects.new(s.name+'_bones', a); S.collection.objects.link(s.arm)
        bpy.context.view_layer.objects.active = s.arm; bpy.ops.object.mode_set(mode='EDIT')
        for n, h, t, p in bones:
            b = a.edit_bones.new(n); b.head = V(h); b.tail = V(t)
            if p: b.parent = a.edit_bones[p]
        bpy.ops.object.mode_set(mode='OBJECT'); bpy.ops.object.select_all(action='DESELECT')
        for pb in s.arm.pose.bones: pb.rotation_mode = 'QUATERNION'
        for o in s.parts: o.select_set(True)
        bpy.context.view_layer.objects.active = s.parts[0]; bpy.ops.object.join(); o = s.parts[0]; o.name = s.name; s.obj = o
        o.parent = s.arm; o.modifiers.new('bones', 'ARMATURE').object = s.arm
        s.tris = sum(len(p.vertices)-2 for p in o.data.polygons); return s
    def action(s, name, frames, pose):
        # pose(frame) -> {bone: (turn in the creature's axes, shift or None)}
        s.arm.animation_data_create(); ac = bpy.data.actions.new(s.name+'_'+name); s.arm.animation_data.action = ac
        for f in range(frames+1):
            for n, (q, d) in pose(f % frames).items():
                r = s.arm.data.bones[n].matrix_local.to_quaternion(); pb = s.arm.pose.bones[n]
                pb.rotation_quaternion = r.inverted() @ q @ r; pb.keyframe_insert('rotation_quaternion', frame=f)
                if d is not None: pb.location = r.inverted() @ V(d); pb.keyframe_insert('location', frame=f)
        s.actions[name] = (ac, frames)
    def use(s, name):
        ac = s.actions[name][0]; ad = s.arm.animation_data; ad.action = ac
        if hasattr(ac, 'slots') and len(ac.slots): ad.action_slot = ac.slots[0]
    def export(s, path):
        bpy.ops.object.select_all(action='DESELECT'); s.obj.select_set(True); s.arm.select_set(True)
        ad = s.arm.animation_data; ad.action = None
        for n, (ac, fr) in s.actions.items():
            t = ad.nla_tracks.new(); t.name = n; t.strips.new(n, 0, ac).name = n
        bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', use_selection=True, export_animation_mode='NLA_TRACKS')
        for t in list(ad.nla_tracks): ad.nla_tracks.remove(t)
def Q(axis, deg): return Quaternion(axis, math.radians(deg))
def spec_of(name):
    d = f'{ROOT}/beasts/beast-sm{name}'; return d+'/source/', json.load(open(d+'/brief.json'))

# ---------- butterflies and the moth ----------
def insect(name, far=False):
    d, sp = spec_of(name); moth = sp['kind'] == 'moth'; A = load(d+'above.png'); H, W = A.shape[:2]; a = sp['above']
    B = load(d+'below.png') if 'below' in sp else None
    if name == 'icarus': A[:,:,:3] = np.clip(A[:,:,:3]*1.3, 0, 1)
    head = np.array(a['head']); tail = np.array(a['tail']); f = (head-tail)/np.linalg.norm(head-tail); rt = np.array((-f[1], f[0])); cen = tail + (head-tail)*.62
    half = a['half']; yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    lat = (xx-cen[0])*rt[0] + (yy-cen[1])*rt[1]; al = A[:,:,3]
    xs = np.where(al.max(0) > .5)[0]; sc = sp['span']/(xs.max()-xs.min()); halfspan = sp['span']/2
    def p3(px, py, z=0.):
        q = np.array((px, py)) - cen; return V((float(q@f)*sc, -float(q@rt)*sc, z))
    def split_y(pts): P = sorted(pts); return np.interp(xx, [p[0] for p in P], [p[1] for p in P])
    sl, sr = split_y(a['splitL']), split_y(a['splitR']); sy = np.where(lat < 0, sl, sr)
    if B is not None:
        b = sp['below']; bh, bw = B.shape[:2]; byy, bxx = np.mgrid[0:bh, 0:bw]
        bc = np.array(b['tail']) + (np.array(b['head'])-np.array(b['tail']))*.62
        bsl = np.interp(bxx, *zip(*sorted(b['splitL']))); bsr = np.interp(bxx, *zip(*sorted(b['splitR'])))
        bsy = np.where(bxx < bc[0], bsl, bsr)
    nm = None if far else image(name+'_n', normals(A, 2.5), True)
    c = Creature(name+('_far' if far else '')); rng = np.random.default_rng(3); noise = rng.random((64,64))
    step = max(6, int(W/(11 if far else 64)))
    for sd, side in ((-1,'L'), (1,'R')):
        wing = (al > .04) & (lat*sd > half*.45)
        for part in ('fore', 'hind'):
            reg = wing & ((yy <= sy) if part == 'fore' else (yy > sy - H*.035))
            if not reg.any(): continue
            top = A.copy(); top[:,:,3] = np.where(reg, al, 0)
            if B is not None:
                breg = (B[:,:,3] > .5) & ((bxx-bc[0])*sd > b['half']*.45) & ((byy <= bsy) if part == 'fore' else (byy > bsy - bh*.035))
                ry, rx = np.where(reg); qy, qx = np.where(breg)
                u = np.clip((xx-rx.min())/max(1, np.ptp(rx)), 0, 1); v = np.clip((yy-ry.min())/max(1, np.ptp(ry)), 0, 1)
                bot = B[(qy.min()+v*np.ptp(qy)).astype(int), (qx.min()+u*np.ptp(qx)).astype(int)].copy()
            else:
                bot = A.copy(); g = bot[:,:,:3].mean(2, keepdims=True); bot[:,:,:3] = bot[:,:,:3]*.6 + g*.4*np.array((1.05,1.,.85))
            bot[:,:,3] = top[:,:,3]
            if far: top, bot = top[::2,::2], bot[::2,::2]
            ry, rx = np.where(reg)
            mt = mat(f'{name}_{side}{part}_top', image(f'{name}_{side}{part}_t', top), rough=.55, alpha=True, glow=.10, bump=nm, cull=True)
            mb = mat(f'{name}_{side}{part}_under', image(f'{name}_{side}{part}_u', bot), rough=.65, alpha=True, glow=.10, cull=True)
            V2 = {}; verts = []; uv = []; faces = []
            def vert(px, py):
                if (px, py) not in V2:
                    dl = abs((px-cen[0])*rt[0]+(py-cen[1])*rt[1])*sc; t = dl/halfspan
                    z = -.05*sp['span']*t*t + (noise[int(py/7)%64, int(px/7)%64]-.5)*.012*sp['span']*t**2 - (.0003 if part == 'hind' else 0) + .0008*(1-min(1, t*3))
                    V2[(px,py)] = len(verts); verts.append(p3(px, py, z)); uv.append((px/W, 1-py/H))
                return V2[(px,py)]
            for y0 in range(max(0, ry.min()-2), ry.max()+1, step):
                for x0 in range(max(0, rx.min()-2), rx.max()+1, step):
                    x1, y1 = min(x0+step, W-1), min(y0+step, H-1)
                    if reg[y0:y1+1, x0:x1+1].any(): faces.append((vert(x0,y0), vert(x0,y1), vert(x1,y1), vert(x1,y0)))
            if not faces: continue
            # face the sky
            p0, p1, p2 = (verts[i] for i in faces[0][:3])
            if (p1-p0).cross(p2-p0).z < 0: faces = [t[::-1] for t in faces]
            c.mesh(verts, faces, mt, f'{part}_{side}', uv)
            c.mesh([v - V((0,0,.00006)) for v in verts], [t[::-1] for t in faces], mb, f'{part}_{side}', uv)
    # body, projected from the photograph
    body = A.copy(); body[:,:,3] = 1
    bt = mat(name+'_body', image(name+'_body', body[::2,::2]), rough=.8)
    def buv(p):
        q = cen + f*(p.x/sc) + rt*(-p.y/sc); return (float(q[0])/W, 1-float(q[1])/H)
    L = float(np.linalg.norm(head-tail))*sc; xh = float((head-cen)@f)*sc; xt = xh-L; hw = half*sc*(.95 if moth else .85)
    prof = [(0,.35),(.06,.72),(.14,.75),(.19,.55),(.25,.92),(.36,1),(.46,.8),(.52,.62),(.62,.8),(.75,.74),(.9,.5),(1,.08)] if not moth else [(0,.35),(.08,.65),(.17,.6),(.22,.85),(.36,1),(.5,.88),(.62,.98),(.74,.95),(.86,.75),(.94,.5),(1,.35)]
    n = 8 if far else 18; droop = lambda t: -hw*.8*max(0, t-.5)**2*3
    rings = [[V((xh-t*L, r*hw*math.cos(k*2*math.pi/n), r*hw*.9*math.sin(k*2*math.pi/n)+droop(t))) for k in range(n)] for t, r in prof]
    c.loft(rings, bt, 'root', buv)
    eye = mat(name+'_eye', col=(.015,.009,.006), rough=.06, coat=1)
    for s_ in (-1,1): c.ball((xh-.09*L, s_*hw*.62, hw*.12), hw*(.32 if moth else .4), eye, n=4 if far else 8)
    col = A[int(head[1]+half*1.5), int(head[0]), :3]
    dark = mat(name+'_limb', col=tuple(float(x) for x in (col*.25)), rough=.6)
    if not far:
        random.seed(5); hv=[]; hf=[]; hu=[]; LL = hw*(.75 if moth else .9)
        for i in range(3500 if moth else 2000):
            t = random.uniform(.03, .93 if moth else .8); ang = random.uniform(0, 6.283); r = np.interp(t, [p[0] for p in prof], [p[1] for p in prof])*hw
            p = V((xh-t*L, r*math.cos(ang), r*.9*math.sin(ang)+droop(t))); dr = V((-random.uniform(.5,1.4), math.cos(ang), math.sin(ang))).normalized()
            side = dr.orthogonal().normalized()*hw*.022; k = len(hv); hv += [p-side, p+side, p+dr*LL*random.uniform(.4,1)*(1 if t < .55 else .55)]
            hf.append((k,k+1,k+2)); hu += [buv(p)]*3
        c.mesh(hv, hf, bt, 'root', hu, smooth=False)
    # antennae (half as thick as round 1) and legs
    span = sp['span']; r0 = .00010
    for s_ in (-1,1):
        al_ = span*(.24 if moth else .3)
        path = [V((xh-.05*L, s_*hw*.3, hw*.5)) + V((al_*u*.78, s_*al_*(u*.48), al_*(u*.42-.12*u*u))) for u in (0,.2,.4,.6,.75,.86,.94,1)]
        rad = [r0]*5+[r0*1.8, r0*(3.2 if not moth else 4), r0*1.2] if not moth else [r0*1.3, r0*1.5, r0*2, r0*2.6, r0*3, r0*3.2, r0*2.4, r0*.6]
        c.tube(path, rad, dark, sides=3 if far else 6)
        if far: continue
        for x, dx, reach in ((xh-.22*L, .16, .8), (xh-.32*L, .02, 1.), (xh-.42*L, -.2, 1.05)):
            h0 = V((x, s_*hw*.45, -hw*.6))
            knee = h0 + V((dx*L*.35, s_*hw*1.5*reach, -hw*.4)); ankle = h0 + V((dx*L*.75, s_*hw*1.9*reach, -hw*2.3)); foot = ankle + V((dx*L*.25, s_*hw*.5, -hw*.25))
            c.tube([h0, knee, ankle, foot], [.00022, .00016, .0001, .00006], dark, 'leg_'+('L' if s_ > 0 else 'R'), sides=5)
    zf = -hw*3.1
    bones = [('root', (xt,0,0), (xh,0,0), None)]
    for sd, side, yv in ((-1,'L',1), (1,'R',-1)):
        for part, x0 in (('fore', xh-.28*L), ('hind', xh-.42*L)):
            bones.append((f'{part}_{side}', (x0-.004, yv*half*sc*.45, 0), (x0+.004, yv*half*sc*.45, 0), 'root'))
    if not far: bones += [('leg_L', (xh-.3*L, hw*.45, -hw*.6), (xh-.3*L, hw*2, -hw*.6), 'root'), ('leg_R', (xh-.3*L, -hw*.45, -hw*.6), (xh-.3*L, -hw*2, -hw*.6), 'root')]
    c.finish(bones); c.foot = zf; legs = not far
    def pose(th, thh, bob=0., pitch=0., tuck=0.):
        # th: fore wing angle above level, thh: hind wing. Left is +Y
        P = {'root': (Q(Y, -pitch), (0,0,bob)), 'fore_L': (Q(X, th), None), 'hind_L': (Q(X, thh), None), 'fore_R': (Q(X, -th), None), 'hind_R': (Q(X, -thh), None)}
        if legs: P['leg_L'] = (Q(X, -tuck)@Q(Y, tuck*.6), None); P['leg_R'] = (Q(X, tuck)@Q(Y, tuck*.6), None)
        return P
    random.seed(11); ang = []
    if moth:
        for f_ in range(60): ang.append(12 + 55*math.cos(2*math.pi*f_/3.0) + 5*math.sin(f_*.41))
    else:
        # beats of uneven length and depth, two short glides
        seq = [(8,1),(7,.85),(9,1),(6,.7),('glide',14),(9,1.05),(8,.9),(7,1),(10,.8),('glide',9),(6,1),(8,.95)]
        for k, v in seq:
            start = ang[-1] if ang else 68
            if k == 'glide':
                for i in range(v): t = (i+1)/v; ang.append(16 + (start-16)*max(0,1-t*3) + 4*math.sin(t*5))
                for i in range(3): ang.append(16 + 50*(i+1)/3)
            else:
                up = 14 + 56*v; dn = 14 - 50*v
                for i in range(k):
                    t = (i+1)/k; ang.append(up + (dn-up)*(.5-.5*math.cos(math.pi*t/.45)) if t <= .45 else dn + (up-dn)*(.5-.5*math.cos(math.pi*(t-.45)/.55)))
    N = len(ang)
    def fly(fr):
        th = ang[fr]; lag = ang[(fr-1) % N]; vel = (ang[fr]-ang[(fr-2) % N])/2
        bob = 0 if moth else -span*.10*math.sin(math.radians((ang[(fr-2)%N]-14)))*.8
        if moth: bob = span*.02*math.sin(fr*2*math.pi/20)
        return pose(th, lag*.85, bob, (4 if moth else -vel*.35), 35)
    c.action('fly', N, fly)
    def rest_(fr):
        t = fr/90
        if moth: a_ = 6
        else: a_ = 10 + 76*min(1, t/.25) if t < .55 else (86 - 60*min(1, (t-.55)/.2) if t < .8 else 26 + 60*(t-.8)/.2)
        return pose(a_, a_*(.97 if not moth else .8), 0, 6, 0)
    c.action('rest', 90, rest_)
    return c

# ---------- fish ----------
def fish(name, far=False):
    d, sp = spec_of(name); A = load(d+'side.png'); H, W = A.shape[:2]; s = sp['side']; al = A[:,:,3]
    xs = np.where(al.max(0) > .5)[0]; sc = sp['length']/(xs.max()-xs.min())
    top = sorted(s['top']); bot = sorted(s['bot']); sx, sy = s['snout']; rx, ry = s['root']
    ftop = lambda x: float(np.interp(x, [p[0] for p in top], [p[1] for p in top])); fbot = lambda x: float(np.interp(x, [p[0] for p in bot], [p[1] for p in bot]))
    x0 = rx; x1 = max(sx, top[-1][0], bot[-1][0]); cx = x0 + (x1-x0)*.55; cz = (sy+ry)/2
    p3 = lambda px, pz, y=0.: V(((px-cx)*sc, y, (cz-pz)*sc))
    hmax = max(fbot(x)-ftop(x) for x in np.linspace(x0, x1, 60)); T = sp['thick']*hmax*.5*sc
    ex, ez = s['eye'][0]; er = s['eye_r']; gx, gz = s['gill']; mx, mz = s['mouth']
    nm = None if far else image(name+'_n', normals(A, 3.5), True)
    rgb = A.copy(); rgb[:,:,3] = 1
    skin = mat(name+'_skin', image(name+'_skin', rgb[::2,::2] if far else rgb), rough=.24, metal=.38, coat=.6, bump=nm, glow=.02)
    uvp = lambda px, pz: (px/W, 1-pz/H)
    def half_w(px):
        u = (x1-px)/(x1-x0)       # 0 snout, 1 tail root
        h = (fbot(px)-ftop(px))/hmax
        k = np.interp(u, [0,.08,.2,.4,.6,.8,.92,1], [.75,1.0,1.12,1.0,.85,.6,.5,.45])
        return T*float(k)*max(h,.02)**.6
    ns, n = (14, 10) if far else (90, 40)
    st = list(x0 + (x1-x0)*(1-(1-np.linspace(0,1,ns))**1.35)); st = [x0-(x1-x0)*.035] + st
    rings = []; uvs = []
    for i, px in enumerate(st):
        q = max(px, x0); zt, zb = ftop(q), fbot(q); mid = (zt+zb)/2; hh = (zb-zt)/2; w = half_w(q)
        if px < x0: hh *= .55; w *= .35
        if i == len(st)-1: hh = max(hh*.5, 1); w *= .3
        ring = []
        for k in range(n):
            a_ = 2*math.pi*k/n; c_, s_ = math.cos(a_), math.sin(a_)
            pz = mid - hh*math.copysign(abs(c_)**.9, c_); y = w*math.copysign(abs(s_)**.82, s_)
            if not far:
                zr = (pz-mid)/max(hh,1)
                # gill cover: a crescent edge that stands a little proud of the body behind it
                gl = gx - .045*(x1-x0)*max(0, 1-zr*zr) ; dd = (px-gl)/((x1-x0)*.05)
                if 0 <= dd < 1: y *= 1 + .09*(1-dd)**2
                elif -.18 < dd < 0: y *= .97
                # mouth cleft between two lips
                if px > mx:
                    m_ = (pz-mz)/(hmax*.022)
                    if abs(m_) < 2.5: y *= 1 - .22*math.exp(-m_*m_) + .10*math.exp(-(abs(m_)-1.4)**2*3)
                de = math.hypot(px-ex, pz-ez)/(er*1.5)
                if de < 1: y *= 1 - (er*sc*.45/max(w,1e-5))*(1-de*de)
            ring.append(p3(px, pz, y))
        rings.append(ring)
    def body_uv(p):
        px = p.x/sc+cx; pz = cz-p.z/sc; q = min(max(px, x0), x1-2); zt, zb = ftop(q), fbot(q); pad = min(4, (zb-zt)*.2)
        return uvp(q if px > x1-2 else px, min(max(pz, zt+pad), zb-pad))
    nb = 3 if far else 8
    bonex = [x1 - (x1-x0)*k/nb for k in range(nb+1)]; tip = float(xs.min()); bonex[-1] = tip + (x0-tip)*.4
    heads = [p3(x, cz).x for x in bonex]; centres = [(heads[i]+heads[i+1])/2 for i in range(nb)]
    def weight(p):
        if p.x >= centres[0]: return {'s0': 1.}
        if p.x <= centres[-1]: return {f's{nb-1}': 1.}
        for i in range(nb-1):
            if centres[i] >= p.x >= centres[i+1]:
                t = (centres[i]-p.x)/(centres[i]-centres[i+1]); return {f's{i}': 1-t, f's{i+1}': t}
    c = Creature(name+('_far' if far else ''))
    c.loft(rings, skin, weight, body_uv)
    # fins: what the photograph shows outside the body, as thin membranes, fading toward the tips
    yy, xx = np.mgrid[0:H, 0:W]
    tx = np.array([ftop(x) for x in range(W)]); bx = np.array([fbot(x) for x in range(W)])
    inner = (xx >= x0+4) & (xx <= x1) & (yy > tx[None,:]+4) & (yy < bx[None,:]-4)
    out = np.maximum(np.maximum(tx[None,:]-yy, yy-bx[None,:]), x0-xx).astype(np.float32)
    fin = A.copy(); fin[:,:,3] = np.where(inner, 0, al*(1 - .5*np.clip(out/(hmax*.45), 0, 1)))
    fm = mat(name+'_fin', image(name+'_fin', fin[::2,::2] if far else fin), rough=.3, coat=.3, alpha=True, glow=.06, bump=nm)
    step = max(4, int(W/(14 if far else 90))); V2 = {}; verts = []; uv = []; faces = []
    def vert(px, py):
        if (px,py) not in V2:
            o_ = max(0, float(out[py,px]))/hmax; V2[(px,py)] = len(verts); verts.append(p3(px, py, math.sin(px*95/W)*T*.05*min(1,o_*6))); uv.append(uvp(px,py))
        return V2[(px,py)]
    for y0 in range(0, H-1, step):
        for x_ in range(0, W-1, step):
            xa, ya = min(x_+step, W-1), min(y0+step, H-1)
            if (fin[y0:ya+1, x_:xa+1, 3] > .04).any(): faces.append((vert(x_,y0), vert(x_,ya), vert(xa,ya), vert(xa,y0)))
    c.mesh(verts, faces, fm, weight, uv)
    # pectoral fins: a soft leaf behind each gill cover, skin of the tail membrane
    q = gx - (x1-x0)*.05; zp = cz + (fbot(q)-cz)*.35; Lp = (x1-x0)*.17
    tu = uvp(float(xs.min())+(x0-xs.min())*.6, ry)
    pm = mat(name+'_pec', image(name+'_pec', np.full((4,4,4), (*np.clip(A[int(ry), int(x0-(x0-xs.min())*.4), :3]*1.15,0,1), .5), np.float32)), rough=.25, alpha=True, coat=.5)
    for sd in (-1,1):
        base = p3(q, zp, sd*(half_w(q)*.98)); pts = [base]; K = 9
        for i in range(K):
            t = i/(K-1); ang = math.radians(-32 + 42*t); ln = Lp*sc*(.65+.35*math.sin(math.pi*t*.9))
            pts.append(base + V((-math.cos(ang)*ln, sd*ln*.34, math.sin(ang)*ln)))
        c.mesh(pts, [(0,i,i+1) for i in range(1,K)], pm, ('pec_R' if sd < 0 else 'pec_L') if not far else weight, [tu]*len(pts))
    if not far:
        # the eye: a dome set in its socket, the photograph's own iris and pupil, a thin metal ring
        eyem = mat(name+'_eyeball', image(name+'_skin2', rgb), rough=.04, coat=1, glow=.03)
        ring = mat(name+'_ring', col=(.55,.47,.28), metal=1, rough=.25)
        euv = lambda p: uvp(p.x/sc+cx, cz-p.z/sc)
        w = half_w(ex); zr = (ez-(ftop(ex)+fbot(ex))/2)/((fbot(ex)-ftop(ex))/2); ys_ = w*max(.15, 1-abs(zr)**2.4)**.5
        R = er*sc
        for sd in (-1,1):
            base = p3(ex, ez, sd*(ys_-R*.5))
            rr = [[base + V((R*f_*math.cos(k*math.pi/12), sd*R*.7*math.sqrt(max(0,1-f_*f_*.8)), R*f_*math.sin(k*math.pi/12))) for k in range(24)] for f_ in (1,.85,.6,.35,.08)]
            c.loft(rr, eyem, 's0', euv)
            c.tube([base + V((R*1.04*math.cos(k*math.pi/12), sd*R*.38, R*1.04*math.sin(k*math.pi/12))) for k in range(25)], [R*.09]*25, ring, 's0')
    bones = [(f's{i}', (heads[i],0,0), (heads[i+1],0,0), f's{i-1}' if i else None) for i in range(nb)]
    if not far: bones += [(f'pec_{n_}', p3(q, zp, sd*half_w(q)), p3(q-Lp, zp, sd*half_w(q)*1.5), 's1') for sd, n_ in ((-1,'R'),(1,'L'))]
    c.finish(bones)
    Lm = sp['length']
    def wave(fr, N, amp=1., bend=0., yaw=0.):
        P = {}; prev = 0.
        for i in range(nb):
            u = (i+.5)/nb; Aamp = Lm*(.012 + .11*u*u)*amp; lam = 1.05*Lm
            dist = (heads[0]-centres[i])
            ph = 2*math.pi*(fr/N - dist/lam)
            # slope of the wave at this piece, as a heading
            slope = (2*math.pi/lam)*Aamp*math.cos(ph) - (Lm*.22*u/max(1e-6, Lm))*amp*math.sin(ph)*.35
            head_ang = math.degrees(math.atan(slope)) + bend*(u-.2)
            P[f's{i}'] = (Q(Z, head_ang-prev + (yaw if i == 0 else 0)), None); prev = head_ang
        P['s0'] = (P['s0'][0], (0, Lm*.012*amp*math.sin(2*math.pi*fr/N), 0))
        if not far:
            for sd, n_ in ((-1,'R'),(1,'L')): P['pec_'+n_] = (Q(Z, sd*(8+14*math.sin(2*math.pi*fr/N*2+sd))), None)
        return P
    N = 24
    c.action('swim', N, lambda fr: wave(fr, N))
    def turn(fr):
        t = fr/60; e = .5-.5*math.cos(math.pi*min(1, max(0, (t-.2)/.5)))
        return wave(fr % N, N, .8, 55*math.sin(math.pi*min(1,max(0,(t-.12)/.6))), 110*e)
    c.action('turn', 60, turn)
    return c

# ---------- pictures ----------
def scene(bg, strength=.9):
    if RENDER:
        S.render.engine = 'CYCLES'; S.cycles.device = 'CPU'; S.cycles.transparent_max_bounces = 32
    w = bpy.data.worlds.new('w'); S.world = w; w.use_nodes = True; n = w.node_tree.nodes['Background']
    n.inputs[0].default_value = (*bg,1); n.inputs[1].default_value = strength
    S.view_settings.view_transform = 'Standard'
    for e, d in ((3.0, (.3,-.6,.75)), (1.1, (-.6,.5,.4))):
        l = bpy.data.lights.new('s','SUN'); l.energy = e; l.angle = .2; o = bpy.data.objects.new('s', l); S.collection.objects.link(o); o.rotation_euler = V(d).to_track_quat('Z','Y').to_euler()
    cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); S.collection.objects.link(co); S.camera = co; cam.sensor_width = 36
    return co
def shoot(co, path, direction, dist, wd, ht, focal_px, target=(0,0,0), samples=24, frame=0):
    if not RENDER: S.frame_set(frame); return
    d = V(direction).normalized(); co.location = V(target) + d*dist; co.rotation_euler = d.to_track_quat('Z','Y').to_euler()
    co.data.lens = 36*focal_px/max(wd,ht); co.data.clip_start = dist*.02; co.data.clip_end = dist*40
    S.render.resolution_x = wd; S.render.resolution_y = ht; S.cycles.samples = samples; S.frame_set(frame)
    S.render.filepath = path; S.render.image_settings.file_format = 'JPEG' if path.endswith('.jpg') else 'PNG'; S.render.image_settings.quality = 88; bpy.ops.render.render(write_still=True)

def single():
    kind = spec_of(C)[1]['kind']; make = fish if kind == 'fish' else insect
    c = make(C); far = make(C, True)
    size = spec_of(C)[1]['length' if kind == 'fish' else 'span']
    info = dict(creature=C, tris=c.tris, far_tris=far.tris, bones=len(c.arm.data.bones), size_m=size, actions={n: f for n, (a, f) in c.actions.items()})
    c.export(f'{OUT}/{C}.glb'); far.export(f'{OUT}/{C}_far.glb')
    print('INFO', json.dumps(info)); json.dump(info, open(f'{OUT}/{C}.json','w'))
    if not RENDER: return
    far.obj.hide_render = True
    co = scene((.10,.22,.27) if kind == 'fish' else (.36,.46,.55), 1.0)
    F = 800*3.1; dd = size*3.4
    main = 'swim' if kind == 'fish' else 'fly'
    if kind == 'fish':
        c.use(main)
        shoot(co, f'{OUT}/{C}_near.png', (0,-1,.06), dd, 900, 600, 900*3.1, (-size*.02,0,0), 48)
        shoot(co, f'{OUT}/{C}_near2.png', (.75,-.65,.25), dd, 900, 600, 900*3.1, (0,0,0), 48)
        shoot(co, f'{OUT}/{C}_head.png', (.35,-1,.08), size*1.2, 700, 700, 700*3.0, (size*.28,0,0), 48)
        view = (.15,-1,.1)
    else:
        c.use('rest')
        shoot(co, f'{OUT}/{C}_near.png', (-.001,0,1), dd, 800, 800, F, (0,0,0), 48, 0)
        shoot(co, f'{OUT}/{C}_near2.png', (.35,-.55,.76), dd, 800, 800, F, (0,0,0), 48, 5)
        shoot(co, f'{OUT}/{C}_head.png', (.6,-.7,.35), size*1.1, 700, 700, 700*2.6, (size*.1,0,0), 48, 5)
        shoot(co, f'{OUT}/{C}_under.png', (.1,-1,.05), dd, 800, 800, F, (0,0,size*.1), 48, 40)
        view = (.35,-.55,.76)
    c.use(main)
    shoot(co, f'{OUT}/{C}_1m.png', view, 1.0, 320, 320, 960, (0,0,0), 48, 3)
    play = 3.0
    shoot(co, f'{OUT}/{C}_play.png', view, play, 160, 160, 960, (0,0,0), 48, 3)
    c.obj.hide_render = True; far.obj.hide_render = False; far.use(main)
    shoot(co, f'{OUT}/{C}_far.png', view, play, 160, 160, 960, (0,0,0), 48, 3)
    c.obj.hide_render = False; far.obj.hide_render = True
    if FILM:
        fd = f'{OUT}/film_{C}'; os.makedirs(fd, exist_ok=True); f = 0
        if kind == 'fish':
            for nm in ('swim','swim','swim','turn'):
                c.use(nm)
                for k in range(c.actions[nm][1]):
                    v = (.1,-.75,.66) ; shoot(co, f'{fd}/{f:03d}.jpg', v, size*3.6, 480, 360, 480*2.9, (0,0,0), 10, k); f += 1
        else:
            for nm in ('fly','rest'):
                c.use(nm)
                for k in range(c.actions[nm][1]):
                    shoot(co, f'{fd}/{f:03d}.jpg', (.5,-.8,.35), size*4.0, 420, 420, 420*3.0, (0,0,0), 10, k); f += 1

# ---------- swarms ----------
def copies(c, count, action, place):
    ac, N = c.actions[action]; out = []
    c.arm.animation_data.action = None
    for i in range(count):
        a = c.arm.copy(); o = c.obj.copy(); S.collection.objects.link(a); S.collection.objects.link(o); o.parent = a; o.modifiers['bones'].object = a
        a.animation_data_clear(); a.animation_data_create(); t = a.animation_data.nla_tracks.new()
        st = t.strips.new('s', -random.randrange(N), ac); st.repeat = 20
        out.append(a); place(i, a)
    c.obj.hide_render = True; return out
def meadow():
    random.seed(8)
    co = scene((.52,.68,.85), 1.0)
    c0 = Creature('ground')
    def flat(col, r=.7): return mat('m', col=col, rough=r)
    c0.mesh([(-6,-6,-.25),(6,-6,-.25),(6,6,-.25),(-6,6,-.25)], [(0,1,2,3)], flat((.07,.13,.025)))
    greens = [flat((.09,.2,.03)), flat((.16,.27,.05))]
    for g in greens:
        vs=[]; fs=[]
        for i in range(5000):
            x, y = random.uniform(-1.6,1.8), random.uniform(-.9,2.2); h = random.uniform(.05,.17); lx, ly = random.uniform(-.04,.04), random.uniform(-.04,.04); k = len(vs)
            vs += [V((x-.003,y,-.25)), V((x+.003,y,-.25)), V((x+lx,y+ly,-.25+h))]; fs.append((k,k+1,k+2))
        c0.mesh(vs, fs, g, smooth=False)
    petals = [flat((.85,.82,.75)), flat((.85,.55,.03)), flat((.42,.12,.45)), flat((.7,.06,.04))]; heart = flat((.5,.28,.02))
    for i in range(240):
        x, y = random.uniform(-1.1,1.3), random.uniform(-.6,1.6); z = -.25+random.uniform(.08,.2); m = random.choice(petals); r = random.uniform(.012,.022)
        c0.tube([(x,y,-.25),(x+.005,y,z)], [.0016,.0012], greens[0], sides=3)
        n = random.choice((5,6,8))
        for k in range(n):
            a = 2*math.pi*k/n; u = V((math.cos(a), math.sin(a), 0)); w = V((-u.y, u.x, 0))*r*.38; p = V((x+.005,y,z))
            c0.mesh([p, p+u*r*.65-w+Z*r*.1, p+u*r+Z*r*.22, p+u*r*.65+w+Z*r*.1], [(0,1,2,3)], m)
        c0.ball((x+.005,y,z+.002), (r*.25,r*.25,r*.16), heart, n=4)
    kinds = [k for k in ('machaon','podalirius','atalanta','icarus','moth') if os.path.exists(f'{ROOT}/beasts/beast-sm{k}/brief.json')]
    flyers = []
    for j, k in enumerate(kinds):
        c = insect(k)
        def place(i, a, j=j):
            flyers.append((a, V((random.uniform(-.45,.45), random.uniform(-.15,.55), random.uniform(-.1,.2))), random.uniform(0,6.28), random.choice((-1,1))*random.uniform(.5,1.1), random.uniform(.08,.22), k))
        copies(c, 2 if k != 'machaon' else 3, 'fly', place); c.arm.hide_render = True
    for f in range(120):
        t = f/30
        for a, p, ph, w, r, k in flyers:
            q = ph + w*t*(1.6 if k == 'moth' else 1)
            a.location = p + V((r*math.cos(q), r*math.sin(q), .04*math.sin(q*2.3+ph)))
            a.rotation_euler = (0, 0, q + math.copysign(math.pi/2, w)); a.keyframe_insert('location', frame=f); a.keyframe_insert('rotation_euler', frame=f)
    fd = f'{OUT}/film_meadow'; os.makedirs(fd, exist_ok=True)
    for f in range(120 if FILM else 1): shoot(co, f'{fd}/{f:03d}.jpg', (0,-1,.42), 1.25, 854, 480, 854*1.35, (0,.1,-.07), 8, f)
def shoal():
    random.seed(9); co = scene((.015,.11,.16), 1.4); c = fish('sardine'); far = fish('sardine', True); c.obj.hide_render = True
    swim = []
    def place(i, a):
        swim.append((a, V((random.uniform(-.75,.75), random.uniform(-.2,.6), random.gauss(0,.11))), random.uniform(0,6.28), random.uniform(.9,1.1)))
    copies(far, 30, 'swim', lambda i, a: place(i, a)); copies(c, 14, 'swim', lambda i, a: place(i, a)); c.arm.hide_render = far.arm.hide_render = True
    for f in range(120):
        t = f/30
        for a, p, ph, v in swim:
            x = p.x + .22*t*v - .45
            a.location = (x, p.y + .12*math.sin(x*2.2), p.z + .015*math.sin(ph+t*2)); a.rotation_euler = (0, 0, math.atan(.264*math.cos(x*2.2)))
            a.keyframe_insert('location', frame=f); a.keyframe_insert('rotation_euler', frame=f)
    fd = f'{OUT}/film_shoal'; os.makedirs(fd, exist_ok=True)
    for f in range(120 if FILM else 1): shoot(co, f'{fd}/{f:03d}.jpg', (0,-1,.15), 1.7, 960, 540, 960*1.25, (0,.1,0), 10, f)
{'meadow': meadow, 'shoal': shoal}.get(C, single)()
print('DONE', C)
