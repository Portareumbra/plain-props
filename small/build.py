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
            for b, x in (weights(V(v)) if callable(weights) else (weights[i] if isinstance(weights, list) else {weights: 1.})).items(): G.setdefault(b, []).append((i, x))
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
            for n, v in pose(f % frames).items():
                q, d = v[0], v[1]
                r = s.arm.data.bones[n].matrix_local.to_quaternion(); pb = s.arm.pose.bones[n]
                pb.rotation_quaternion = r.inverted() @ q @ r; pb.keyframe_insert('rotation_quaternion', frame=f)
                if d is not None: pb.location = r.inverted() @ V(d); pb.keyframe_insert('location', frame=f)
                if len(v) > 2: pb.scale = (v[2],)*3; pb.keyframe_insert('scale', frame=f)
        s.actions[name] = (ac, frames)
    def use(s, name):
        ac = s.actions[name][0]; ad = s.arm.animation_data; ad.action = ac
        if hasattr(ac, 'slots') and len(ac.slots): ad.action_slot = ac.slots[0]
    def export(s, path, extra=None):
        bpy.ops.object.select_all(action='DESELECT'); s.obj.select_set(True); s.arm.select_set(True)
        if extra: extra.select_set(True)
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
    step = max(6, int(W/(11 if far else 38)))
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
        random.seed(5); hv=[]; hf=[]; hu=[]; LL = hw*(.28 if moth else .9)
        for i in range(6000 if moth else 900):
            t = random.uniform(.03, .93 if moth else .8); ang = random.uniform(0, 6.283); r = np.interp(t, [p[0] for p in prof], [p[1] for p in prof])*hw
            p = V((xh-t*L, r*math.cos(ang), r*.9*math.sin(ang)+droop(t))); dr = V((-random.uniform(.5,1.4), math.cos(ang), math.sin(ang))).normalized()
            side = dr.orthogonal().normalized()*hw*(.012 if moth else .022); k = len(hv); hv += [p-side, p+side, p+dr*LL*random.uniform(.4,1)*(1 if t < .55 else .55)]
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
            h0 = V((x, s_*hw*.45, -hw*.6)); reach *= .6 if moth else 1
            knee = h0 + V((dx*L*.35, s_*hw*1.5*reach, -hw*.4)); ankle = h0 + V((dx*L*.75, s_*hw*1.9*reach, -hw*2.3)); foot = ankle + V((dx*L*.25, s_*hw*.5, -hw*.25))
            knee.z *= (.75 if moth else 1); ankle.z *= (.65 if moth else 1); foot.z *= (.65 if moth else 1)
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
        return pose(th, lag*.85, bob, (4 if moth else -vel*.35), 75 if moth else 35)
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
    skin = mat(name+'_skin', image(name+'_skin', rgb[::2,::2] if far else rgb), rough=.58, metal=.06, coat=0., bump=nm, glow=.02)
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
        px = p.x/sc+cx; pz = cz-p.z/sc
        f_ = max(0., (px-(x1-(x1-x0)*.16))/((x1-x0)*.16)); px -= f_*abs(p.y)/sc*1.4
        q = min(max(px, x0), x1-2); zt, zb = ftop(q), fbot(q); pad = min(4, (zb-zt)*.2)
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
    if not far:
        lip = mat(name+'_lip', col=tuple(float(v)*.45 for v in A[int(mz), int(mx-3), :3]), rough=.6)
        def side_y(px, pz):
            zt, zb = ftop(px), fbot(px); zr = (pz-(zt+zb)/2)/max((zb-zt)/2, 1); return half_w(px)*max(0, 1-abs(zr)**2.4)**.45
        for sd in (-1,1):
            ms = [(mx + (x1-mx)*t, mz - (mz-sy)*t) for t in (0,.25,.5,.75,.97)]
            for off, rad in ((-.016, .011), (.016, .009)):
                c.tube([p3(px, pz+off*hmax, sd*(side_y(px, pz+off*hmax)+.002*hmax*sc)) for px, pz in ms], [hmax*sc*rad*v for v in (.5,1,1,.9,.6)], lip, 's0', sides=6)
            zt, zb = ftop(gx), fbot(gx); gp = []
            for u in np.linspace(-.72, .8, 10):
                pz = (zt+zb)/2 + u*(zb-zt)/2; px = gx - .045*(x1-x0)*(1-u*u); gp.append(p3(px, pz, sd*side_y(px, pz)*1.035))
            c.tube(gp, [hmax*sc*.006*v for v in (.3,.8,1,1,1,1,1,1,.8,.3)], lip, 's0', sides=5)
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
    if not far:
        # the eye: a dome set in its socket, the photograph's own iris and pupil, a thin metal ring
        eyem = mat(name+'_eyeball', image(name+'_skin2', rgb), rough=.12, coat=.4, glow=.03)
        ring = mat(name+'_ring', col=(.22,.2,.15), metal=.9, rough=.35)
        euv = lambda p: uvp(p.x/sc+cx, cz-p.z/sc)
        w = half_w(ex); zr = (ez-(ftop(ex)+fbot(ex))/2)/((fbot(ex)-ftop(ex))/2); ys_ = w*max(.15, 1-abs(zr)**2.4)**.5
        R = er*sc*.9
        for sd in (-1,1):
            base = p3(ex, ez, sd*(ys_-R*.5))
            rr = [[base + V((R*f_*math.cos(k*math.pi/12), sd*R*.7*math.sqrt(max(0,1-f_*f_*.8)), R*f_*math.sin(k*math.pi/12))) for k in range(24)] for f_ in (1,.85,.6,.35,.08)]
            c.loft(rr, eyem, 's0', euv)
            c.tube([base + V((R*1.04*math.cos(k*math.pi/12), sd*R*.38, R*1.04*math.sin(k*math.pi/12))) for k in range(25)], [R*.045]*25, ring, 's0')
    bones = [(f's{i}', (heads[i],0,0), (heads[i+1],0,0), f's{i-1}' if i else None) for i in range(nb)]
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
        return P
    N = 24
    c.action('swim', N, lambda fr: wave(fr, N))
    def turn(fr):
        t = fr/60; e = .5-.5*math.cos(math.pi*min(1, max(0, (t-.2)/.5)))
        P = wave(fr % N, N, .8, 55*math.sin(math.pi*min(1,max(0,(t-.12)/.6))), 110*e)
        mid = V((-Lm*.45, 0, 0)); d_ = mid - Q(Z, 110*e)@mid + V((0, 0, 0))
        P['s0'] = (P['s0'][0], tuple(d_ + V(P['s0'][1]))); return P
    c.action('turn', 60, turn)
    return c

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

# ---------- birds and insects: a body lofted through cross sections marked on one CC0 photograph ----------
def lerp(a, b, t): return a + (b-a)*t
def col(c): return tuple(float((v/255)**2.2) for v in c)
def spline(P, k):
    out = []
    for i in range(len(P)-1):
        a, b, c, d = P[max(i-1,0)], P[i], P[i+1], P[min(i+2,len(P)-1)]
        for j in range(k):
            t = j/k; out.append(.5*(2*b + (c-a)*t + (2*a-5*b+4*c-d)*t*t + (3*b-a-3*c+d)*t**3))
    return out + [P[-1]]
class Body:
    def __init__(s, name, sp, A, far):
        s.sp = sp; s.A = A; s.H, s.W = A.shape[:2]; s.top = sp['plane'] == 'top'
        P = [np.array(p, float) for p in sp['pairs']]; m0 = (P[0][:2]+P[0][2:])/2; m1 = (P[-1][:2]+P[-1][2:])/2
        s.fwd = (m1-m0)/np.linalg.norm(m1-m0) if s.top else np.array((1. if m1[0] > m0[0] else -1., 0.))
        s.up = np.array((-s.fwd[1], s.fwd[0])) if s.top else np.array((0., -1.))
        s.o = np.mean([(p[:2]+p[2:])/2 for p in P], axis=0)
        s.sc = sp['length']/float(np.linalg.norm(m1-m0))
        s.ratio = sp['ratio']; s.S = spline(P, 2 if far else 7); s.n = 12 if far else (26 if sp['kind'] == 'bug' else 32)
    def pos(s, q, depth=0.):
        d = np.asarray(q, float) - s.o
        if s.top: return V((float(d @ s.fwd)*s.sc, float(d @ s.up)*s.sc, depth))
        return Q(Y, s.sp.get('lean', 0)) @ V((float(d @ s.fwd)*s.sc, depth, float(d @ s.up)*s.sc))
    def uv(s, q): return (float(q[0])/s.W, 1-float(q[1])/s.H)
    def depth(s, q):
        # half thickness of the body behind the picture point q
        best = None
        for p in s.S:
            c = (p[:2]+p[2:])/2; h = (p[:2]-p[2:])/2; L = max(np.linalg.norm(h), 1e-3); d = np.asarray(q, float)-c
            along = abs(d[0]*h[1]-d[1]*h[0])/L
            if best is None or along < best[0]: best = (along, L, float(d@h)/L/L)
        _, L, u = best
        return s.ratio*L*s.sc*max(.15, 1-min(1, u*u))**.5
    def loft(s, c, m, w):
        rings, uvs, weights = [], [], []
        N = len(s.S)
        for i, p in enumerate(s.S):
            ct = (p[:2]+p[2:])/2; h = (p[:2]-p[2:])/2; wd = s.ratio*np.linalg.norm(h)*s.sc
            if i in (0, N-1): wd *= .5; h = h*.8
            for k in range(s.n):
                a = 2*math.pi*k/s.n; ca, sa = math.cos(a), math.sin(a)
                q = ct + h*math.copysign(abs(ca)**.85, ca)
                rings.append(s.pos(q, wd*math.copysign(abs(sa)**.85, sa)))
                ax = np.array((-h[1], h[0])); ax /= max(np.linalg.norm(ax), 1e-6)
                uvs.append(s.uv(ct + (q-ct)*(.9 - (.14*ca**4 if s.sp['kind'] == 'bird' else 0)) + (ax*sa*ca*ca*wd/s.sc*.18 if s.sp['kind'] == 'bird' else 0))); weights.append(w(i/(N-1)))
        n = s.n; faces = []
        for i in range(N-1): faces += [(i*n+k, (i+1)*n+k, (i+1)*n+(k+1)%n, i*n+(k+1)%n) for k in range(n)]
        faces += [tuple(range(n)), tuple(range((N-1)*n, N*n))[::-1]]
        a, b, d = rings[faces[n//4][0]], rings[faces[n//4][1]], rings[faces[n//4][2]]
        if (b-a).cross(d-a).dot(a - s.pos((s.S[0][:2]+s.S[0][2:])/2)) < 0: faces = [f[::-1] for f in faces]
        return c.mesh(rings, faces, m, weights, uvs)
def eyeball(c, name, centre, out, r, iris, bone, far, pupil=.5, ring=None):
    out = V(out).normalized(); n = 5 if far else 10
    c.ball(centre, r, mat(name+'_iris', col=col(iris), rough=.12, coat=1, glow=.08), bone, n=n)
    c.ball(V(centre)+out*r*(1-pupil*.72), r*pupil, mat(name+'_pupil', col=(.004,.003,.003), rough=.04, coat=1), bone, n=n)
    if not far:
        c.ball(V(centre)+out*r*1.0+V((r*.22,0,r*.3)), r*.09, mat(name+'_glint', col=(1,1,1), rough=.3, glow=.6), bone, n=4)
        if ring:
            a = out.orthogonal().normalized(); b = out.cross(a)
            c.tube([V(centre)+out*r*.45+(a*math.cos(t)+b*math.sin(t))*r*.98 for t in np.linspace(0, 6.2832, 25)], [r*.08]*25, mat(name+'_lid', col=col(ring), rough=.6), bone)
def feather_tex(name, base, tip, tipfrac, shaft, spots=None, bar=None, seed=1):
    h, w = 256, 64; yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); t = yy/(h-1); u = (xx-(w-1)/2)/(w/2)
    rng = np.random.default_rng(seed)
    a = np.array(base, np.float32)/255 + (np.array(tip, np.float32)/255 - np.array(base, np.float32)/255)*np.clip((t-(1-tipfrac))/.06, 0, 1)[:,:,None]
    barbs = np.sin((yy*.9 - np.abs(u)*38))*.05 + blur(rng.random((h,w)).astype(np.float32), 2)*.3 - .15
    a = a*(1 + barbs[:,:,None])
    if bar: a[(t > bar[0]) & (t < bar[1])] = np.array(bar[2])/255
    if spots:
        for ty in (.5, .68, .86):
            for sd in (-.5, .5):
                d = ((t-ty)/.045)**2 + ((u-sd)/.3)**2; a[d < 1] = np.array(spots)/255
    a[np.abs(u) > .82] *= .78
    a[np.abs(u) < .045*(1.3-t)] = np.array(shaft)/255
    return image(name, np.dstack([a, np.ones((h,w))]).astype(np.float32))
def feather(c, root, direction, length, width, normal, top, under, bone, far, blunt=.5, camber=.05):
    d = V(direction).normalized(); nz = V(normal).normalized(); side = nz.cross(d).normalized()
    ts = [0,.25,.6,.85,1] if far else [0,.08,.2,.35,.5,.65,.78,.88,.95,1]
    verts, uv = [], []; cols = 3
    for t in ts:
        wd = width*.5*(min(1, .45+t*3))*(1-max(0, (t-.62)/.38)**(2 if blunt > .4 else 1.3)*(1-.12*blunt))
        for k in range(cols):
            s = k-1
            verts.append(V(root) + d*(length*t) + side*(wd*s) - nz*(camber*length*(t*t*.7 + abs(s)*.15)))
            uv.append((.5+.5*s*max(wd/(width*.5), .15), t))
    faces = []
    for i in range(len(ts)-1):
        for k in range(cols-1):
            j = i*cols+k; faces.append((j, j+1, j+cols+1, j+cols))
    a, b, e = verts[faces[2][0]], verts[faces[2][1]], verts[faces[2][2]]
    if (b-a).cross(e-a).dot(nz) < 0: faces = [f[::-1] for f in faces]
    c.mesh(verts, faces, top, bone, uv)
    c.mesh([v - nz*length*.004 for v in verts], [f[::-1] for f in faces], under, bone, uv)

def bird(name, far=False):
    d, sp = spec_of(name); A = load(d+'photo.png'); B = Body(name, sp, A, far)
    c = Creature(name+('_far' if far else '')); L = sp['length']
    nm = None if far else image(name+'_n', normals(A, 3.0), True)
    rgb = A.copy(); rgb[:,:,3] = 1
    skin = mat(name+'_skin', image(name+'_skin', rgb[::2,::2] if far else rgb), rough=.72, bump=nm, glow=.04)
    neck = sp.get('neck', .72); owl = 'owl' in sp
    def w(t):
        if owl: return {'root': 1.}
        k = min(1, max(0, (t-neck+.08)/.16)); return {'root': 1-k, 'head': k}
    B.loft(c, skin, w)
    tilt = sp['tilt']; ti = Q(Y, -tilt)            # the body as it stands, seen from the level flying frame
    pr = [(p[:2]+p[2:])/2 for p in B.S]
    mid = B.pos(pr[int(len(pr)*.52)]); tailp = B.pos(pr[int(len(pr)*sp.get('tailroot', .25))]); neckp = B.pos(pr[int(len(pr)*neck)])
    # head, eyes, beak
    if owl:
        o = sp['owl']; F = load(d+'face.png'); F[:,:,3] = 1; fh, fw = F.shape[:2]; hc = B.pos(o['head']); R = o['r']*B.sc
        face = mat(name+'_face', image(name+'_face', F[::2,::2] if far else F), rough=.75, bump=None if far else image(name+'_fn', normals(F, 3.0), True), glow=.05)
        n = 14 if far else 48; fcx, fcy, fhw, fhh = o['face']
        verts, uvf, uvb = [], [], []
        for i in range(n//2+1):
            el = math.pi*i/(n//2) - math.pi/2
            for k in range(n):
                az = 2*math.pi*k/n
                ux, uy, uz = math.cos(el)*math.cos(az), math.cos(el)*math.sin(az), math.sin(el)
                flat = 1 - .16*max(0, ux)**3
                verts.append(hc + V((ux*R*.88*flat, uy*R, uz*R*sp['owl']['flat'])))
                uvf.append((float(fcx + uy*fhw)/fw, 1-float(fcy - uz*fhh)/fh))
                uvb.append(B.uv(np.array(o['back']) + np.array((ux*o['r']*.6 + uy*o['r']*.35, -uz*o['r']*.6 + uy*o['r']*.15))))
        ff, fb = [], []
        for i in range(n//2):
            for k in range(n):
                q = (i*n+k, i*n+(k+1)%n, (i+1)*n+(k+1)%n, (i+1)*n+k)
                (ff if sum(verts[j].x for j in q)/4 > hc.x + R*.44 else fb).append(q)
        c.mesh(verts, ff, face, 'head', uvf); c.mesh(verts, fb, skin, 'head', uvb)
        def on(px, py, push=0.):
            uy = (px-fcx)/fhw; uz = -(py-fcy)/fhh; ux = math.sqrt(max(.02, 1-uy*uy-uz*uz))
            return hc + V((ux*R*.88*(1-.16*ux**3) + push, uy*R, uz*R*o['flat']))
        er = o['er']/fhw*R
        for e in o['eyes']: eyeball(c, name, on(*e, -er*.8), (1, 0, 0), er, sp['iris'], 'head', far, .52, (70,58,30))
        base, tip = on(*o['beak'][0]), on(*o['beak'][1], R*.1)
        bm = mat(name+'_beak', col=col(sp['beakc']), rough=.35)
        c.tube([base + V((-R*.1,0,R*.03)), lerp(base, tip, .45)+V((R*.1,0,0)), lerp(base,tip,.8)+V((R*.08,0,0)), tip], [R*.13, R*.1, R*.06, R*.008], bm, 'head', sides=8)
        headpivot = hc + V((0,0,-R*.7))
    else:
        er = sp['eye'][2]*B.sc; eq = np.array(sp['eye'][:2]); dp = B.depth(eq)
        for sd in (-1,1): eyeball(c, name, B.pos(eq, sd*(dp-er*.5)), (.12, sd, 0), er, sp['iris'], 'head', far, sp.get('pupil', .6), sp.get('ring'))
        bt, bb, tp = (B.pos(q) for q in sp['beak']); bm = mat(name+'_beak', col=col(sp['beakc']), rough=.32, coat=.2); bm2 = mat(name+'_beak2', col=tuple(v*.65 for v in col(sp['beakc'])), rough=.4)
        mouth = lerp(bt, bb, .55); hh = (bt-bb).length
        for a_, m_, lift, thick in ((bt, bm, .03, .5), (bb, bm2, -.01, .4)):
            start = lerp(mouth, a_, .5); hook = V((0,0,-hh*sp.get('hook', 0))) if lift > 0 else V((0,0,0))
            path = [start - (tp-mouth)*.25, start, lerp(start, tp, .5)+V((0,0,hh*lift)), lerp(start,tp,.85), tp+hook]
            rad = [hh*thick*v for v in (.9, 1., .68, .34, .06)]
            c.tube(path, rad, m_, 'head', sides=10 if not far else 5)
        if sp.get('spot'): c.ball(lerp(bb, tp, .68)+V((0,0,hh*.05)), (hh*.28, hh*.23, hh*.14), mat(name+'_spot', col=col((190,45,20)), rough=.4), 'head', n=6)
        headpivot = neckp
    # legs and toes; the feet decide where the ground is
    legm = mat(name+'_leg', col=col(sp['legc']), rough=.55); claw = mat(name+'_claw', col=(.02,.015,.012), rough=.35)
    half = sp['legr']*B.sc; foot_q = np.array(sp['foot']); hip_q = np.array(sp['hip']); gz = B.pos(hip_q).z + float((foot_q-hip_q)@B.up)*B.sc
    for sd, side in ((1,'L'), (-1,'R')):
        dy = sd*sp['legw']*B.sc; hip = B.pos(hip_q, dy*.8); foot = hip + V((float((foot_q-hip_q)@B.fwd)*B.sc + sd*half, dy*.2, float((foot_q-hip_q)@B.up)*B.sc))
        knee = lerp(hip, foot, .45) + V((-(hip-foot).length*.1, 0, 0))
        c.tube([hip, knee, foot+V((0,0,half))], [half*2.2, half*1.05, half*.85], legm, 'leg_'+side, sides=8 if not far else 4)
        T = sp['toe']*B.sc
        for ang, ln in ((-28,1), (4,1.15), (34,.95), (180,.7)):
            dv = V((math.cos(math.radians(ang)), math.sin(math.radians(ang))*1.0, 0))
            p0 = foot+V((0,0,half)); p1 = foot + dv*T*ln*.55 + V((0,0,half*1.1)); p2 = foot + dv*T*ln + V((0,0,half*.4))
            c.tube([p0, p1, p2], [half*.75, half*.6, half*.4], legm, 'leg_'+side, sides=6 if not far else 3)
            if not far: c.tube([p2, p2+dv*half*1.4+V((0,0,-half*.1)), p2+dv*half*2.1+V((0,0,-half*.7))], [half*.34, half*.2, half*.03], claw, 'leg_'+side, sides=5)
    # wings and tail: layers of feathers, built level, then turned to the standing body
    W = sp['wing']; tx = {}
    def fm(kind, part, rough=.62):
        f = W[part]
        t = feather_tex(f'{name}_{part}_{kind}', f['c'] if kind == 'top' else f['u'], f.get('t', f['c']) if kind == 'top' else f.get('tu', f['u']), f.get('tf', 0.01), f.get('shaft', (40,32,26)),
                        f.get('spots') if kind == 'top' else None, f.get('bar'), len(part))
        return mat(f'{name}_{part}_{kind}_m', t, rough=rough, glow=.05, cull=True)
    for part in ('prim', 'sec', 'cov', 'small', 'tail'): tx[part] = (fm('top', part), fm('under', part))
    half_w = B.depth(pr[int(len(pr)*.55)])
    span = sp['span']/2 - half_w*.6; chord = sp['chord']; pointed = sp['pointed']
    turn = lambda v: mid + ti @ (v - mid)
    rot = lambda v: ti @ V(v)
    shoulder = {}
    for sd, side in ((1,'L'), (-1,'R')):
        S0 = mid + V((chord*.28, sd*half_w*.6, sp['shz']*L)); arm = span*.42
        wrist = S0 + V((chord*.12, sd*arm, 0)); shoulder[side] = (turn(S0), turn(wrist), turn(wrist + V((0, sd*span*.4, 0))))
        bw, bh = 'wing_'+side, 'hand_'+side
        def F(root, direction, ln, wd, part, bone, z=0., blunt=.5, rise=0.):
            feather(c, turn(root + V((0,0,z))), rot((direction[0], direction[1]*sd, rise)), ln, wd, rot((0,0,1)), tx[part][0], tx[part][1], bone, far, blunt, .04)
        ns = 5 if far else 11
        for i in range(ns):
            u = i/(ns-1); root = S0.lerp(wrist, u*.97) + V((-chord*.12, 0, -i*chord*.002))
            F(root, (-1, -.12+.22*u), chord*(.88-.08*u)-chord*.12, arm/ns*2.0 if not far else arm/ns*2.4, 'sec', bw, -.0004*L, .7)
        npr = 6 if far else 10; hand = span - arm
        for i in range(npr):
            u = i/(npr-1); root = wrist + V((-chord*.1 - chord*.04*(1-u), sd*hand*.22*u, -i*chord*.001))
            tip = np.array((lerp(-chord*.92, -chord*pointed, u**.8), lerp(hand*.04, hand, u**(.75 if pointed < .8 else .5))))
            base = np.array((root.x-wrist.x, abs(root.y-wrist.y))); vec = tip - base; ln = float(np.linalg.norm(vec))
            F(root, (vec[0]/ln, vec[1]/ln), ln, chord*(.2 if not far else .3)*(1-.3*u*(pointed > .3)), 'prim', bh, i*.00012*L, .6 if pointed < .8 else .2)
        for part, row, lnf, z, cnt in (('cov', 0, .46, .006, 10), ('small', 1, .27, .012, 12)):
            nn = 5 if far else cnt
            for i in range(nn):
                u = i/(nn-1); root = S0.lerp(wrist, u) + V((chord*(.02+.05*row) - chord*.1*(row == 0), 0, 0))
                F(root, (-1, .06+.3*u), chord*lnf*(1-.15*u), arm/nn*2.1, part, bw, z*L*.5, .8)
            for i in range(max(3, nn*2//3)):
                u = i/max(1, nn*2//3-1); root = wrist + V((chord*(.01+.04*row) - chord*.1, sd*hand*.38*u, 0))
                F(root, (-.8+.15*u, .35+.5*u), chord*lnf*(1-.35*u), hand/nn*1.3, part, bh, z*L*.5, .7)
        # the leading edge: flesh of arm and hand
        rc = mat(name+'_arm_'+side, col=col(W['small']['c']), rough=.75)
        c.tube([turn(S0+V((chord*.03,0,0))), turn(S0.lerp(wrist,.5)+V((chord*.08,0,0))), turn(wrist+V((0,0,0)))], [chord*.085, chord*.06, chord*.045], rc, bw, sides=8 if not far else 4)
        c.tube([turn(wrist), turn(wrist+V((-chord*.08, sd*hand*.4, 0)))], [chord*.045, chord*.01], rc, bh, sides=8 if not far else 4)
    nt = 6 if far else 12; tl = sp['taillen']*L
    for i in range(nt):
        u = i/(nt-1)*2-1; ang = math.radians(u*sp['fan'])
        ln = tl*(1 + sp['fork']*abs(u)**3) if sp['fork'] >= 0 else tl*(1 + sp['fork']*u*u)
        feather(c, turn(tailp + V((0, u*half_w*.3, -abs(u)*.001*L + i*.00015*L))), rot((-math.cos(ang), math.sin(ang), 0)), ln,
                tl*(.24 if not far else .42)*(1-.5*abs(u)*(sp['fork'] > .3)), rot((0,0,1)), tx['tail'][0], tx['tail'][1], 'tail', far, .15 if sp['fork'] > .3 else .8, .02)
    bones = [('root', mid, mid + V((L*.1,0,0)), None), ('head', headpivot, headpivot + V((0,0,L*.12)), 'root'), ('tail', turn(tailp), turn(tailp - V((L*.1,0,0))), 'root')]
    for side in 'LR':
        a, b, e = shoulder[side]; bones += [('wing_'+side, a, b, 'root'), ('hand_'+side, b, e, 'wing_'+side)]
        h = B.pos(hip_q, (1 if side == 'L' else -1)*sp['legw']*B.sc*.8); bones.append(('leg_'+side, h, h - V((0,0,L*.1)), 'root'))
    c.finish(bones); c.ground = gz
    AX, AZ = ti @ X, ti @ Z
    def pose(wing=0., th=0., hand=0., sweep=0., pitch=0., bob=(0,0,0), hyaw=0., hpitch=0., tail=0., legs=0., roll=0.):
        s = max(.001, wing)
        P = {'root': (Q(Y, pitch), bob), 'head': (Q(AZ, hyaw) @ Q(Y, hpitch), None), 'tail': (Q(Y, -6*math.sin(th/57.3)), None, max(.001, tail))}
        for sd, side in ((1,'L'), (-1,'R')):
            P['wing_'+side] = (Q(AX, sd*th) @ Q(AZ, sd*sweep), None, s)
            P['hand_'+side] = (Q(AX, sd*hand) @ Q(AZ, sd*sweep*1.4), None, 1.)
            P['leg_'+side] = (Q(Y, legs), None, 1. - .55*min(1, max(0, legs)/60))
        return P
    level = tilt*.85                                    # nose down from the standing pose
    def snap(keys, t):
        v = keys[0][1]
        for at, val in keys:
            if t >= at: v = lerp(v, val, min(1, (t-at)/.035))
        return v
    yaws = [(0,0), (.1,48), (.26,-12), (.4,-55), (.55,-55), (.62,6), (.74,34), (.9,0)]
    nods = [(0,0), (.18,-9), (.3,5), (.47,12), (.66,-6), (.8,0)]
    k = 1.9 if owl else 1.
    c.action('idle', 120, lambda f: pose(hyaw=snap(yaws, f/120)*k, hpitch=snap(nods, f/120)*(.6 if owl else 1), bob=(0,0, -L*.012*(owl and .55 < f/120 < .6))))
    def peck(f):
        t = f/36; e = math.sin(math.pi*min(1, max(0, (t-.1)/.35))) + math.sin(math.pi*min(1, max(0, (t-.55)/.3)))*.8
        return pose(pitch=(tilt+32)*e, hpitch=(12 if owl else 38)*e, bob=(L*.02*e, 0, -L*.03*e), legs=-(tilt+32)*e*.9, hyaw=8*math.sin(t*9)*(t > .85))
    c.action('peck', 36, peck)
    hz = 2*math.pi
    def beat(ph, amp=1.):
        th = 12 + 52*amp*math.cos(ph); hd = 30*amp*math.cos(ph-1.1) - 4
        return th, hd
    per = sp['beat']
    def fly(f):
        ph = hz*f/per; th, hd = beat(ph)
        return pose(1, th, hd, -6, level, (0,0, -L*.05*math.cos(ph+.6)), 0, -level*.9, 1, 65)
    c.action('fly', per*3, fly)
    def glide(f):
        t = f/48; return pose(1, 8 + 2.5*math.sin(t*hz*2), -7, -12, level, (0,0, L*.03*math.sin(t*hz)), 14*math.sin(t*hz), -level*.9, 1, 70, )
    c.action('glide', 48, glide)
    def takeoff(f):
        t = f/30
        crouch = math.sin(math.pi*min(1, t/.3)) if t < .3 else 0
        u = min(1, max(0, (t-.2)/.65)); e = u*u*(3-2*u)
        ph = hz*max(0, t-.2)*30/per; th, hd = beat(ph)
        o = min(1, max(0, (t-.12)/.16))
        return pose(o, lerp(80, th, min(1,u*3)), hd*u, -40*(1-o), lerp(tilt*.5*crouch, level*.6, e), (L*.9*e, 0, L*(1.3*e - .12*crouch)), 0, -level*.6*e, o, -25*crouch + 55*e)
    c.action('takeoff', 30, takeoff)
    return c

# ---------- insects: same body, code wings with veins, jointed legs ----------
def wing_tex(name, tint, clear, stripes):
    h, w = 128, 384; yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); u = xx/(w-1); v = yy/(h-1)
    rng = np.random.default_rng(7); a = np.ones((h,w,4), np.float32); a[:,:,:3] = np.array(tint)/255; a[:,:,3] = clear
    vein = np.zeros((h,w), bool)
    for v0, v1, thick in ((.02,.44,.022), (.2,.4,.014), (.38,.62,.012), (.5,.9,.01), (.6,1.02,.008), (.15,.16,.009)):
        line = v0 + (v1-v0)*u**1.6; vein |= np.abs(v-line) < thick*(1.4-u)
    pts = rng.random((260,2))*(1,1/3.)
    d = np.sqrt((u[:,:,None][::2,::2]-pts[:,0])**2 + ((v[:,:,None][::2,::2]/3.)-pts[:,1])**2); d.sort(axis=2)
    cell = np.kron((d[:,:,1]-d[:,:,0]) < .0022, np.ones((2,2), bool))
    vein |= cell
    a[vein] = (.09,.07,.05,.6)
    if stripes: a[(np.abs(u-.86) < .025) & (v < .1)] = (.05,.04,.03,.95)
    return image(name, a)
def wing_mesh(c, m, root, out, back, length, width, bone, far):
    n = 7 if far else 24; out = V(out).normalized(); back = V(back).normalized()
    verts, uv = [], []
    for i in range(n+1):
        t = i/n
        lead = .10*math.sin(math.pi*t**.8)*width - .02*width*t
        trail = -width*max(.06, math.sin(math.pi*(.12+.88*t**1.25)*.97))**.75
        for k, y in enumerate((lead, lerp(lead, trail, .5), trail)):
            verts.append(V(root) + out*(length*t) - back*y + V((0,0, -length*.03*t*t)))
            uv.append((t, 1-k*.5))
    faces = [(i*3+k, i*3+k+1, i*3+k+4, i*3+k+3) for i in range(n) for k in range(2)]
    c.mesh(verts, faces, m, bone, uv)
def bug(name, far=False):
    d, sp = spec_of(name); A = load(d+'photo.png'); B = Body(name, sp, A, far)
    c = Creature(name+('_far' if far else '')); L = sp['length']
    nm = None if far else image(name+'_n', normals(A, 3.0), True)
    rgb = A.copy(); rgb[:,:,3] = 1
    if sp.get('dark'): rgb[:,:,:3] *= sp['dark']
    skin = mat(name+'_skin', image(name+'_skin', rgb[::2,::2] if far else rgb), rough=sp['rough'], coat=sp.get('coat', 0), bump=nm, glow=.04)
    neck = sp.get('neck', .8)
    def w(t):
        k = min(1, max(0, (t-neck+.03)/.06)); return {'root': 1-k, 'head': k}
    B.loft(c, skin, w)
    pr = [(p[:2]+p[2:])/2 for p in B.S]
    def at(t): return B.pos(pr[int(t*(len(pr)-1))])
    def half(t):
        p = B.S[int(t*(len(B.S)-1))]; h = float(np.linalg.norm(p[:2]-p[2:]))/2*B.sc
        return (h*B.ratio, h) if not B.top else (h, h*B.ratio)        # (to the side, up)
    mid = at(.5)
    for e in sp['eyes']:
        er = e[2]*B.sc; q = np.array(e[:2])
        if B.top:
            p = B.pos(q, half(.92)[1]*.35); eyeball(c, name, p, (.3, 1 if p.y > 0 else -1, .6), er, sp['iris'], 'head', far, .35)
        else:
            dp = B.depth(q)
            for sd in (-1,1): eyeball(c, name, B.pos(q, sd*(dp-er*.45)), (.25, sd, .1), er, sp['iris'], 'head', far, .35)
    hx = B.pos(np.array(sp['eyes'][0][:2])); hx.y = 0
    legm = mat(name+'_leg', col=col(sp['legc']), rough=.45, coat=.2)
    # legs: hip under the thorax, knee out and up, shin down, foot along the ground
    zs = [at(t).z - half(t)[1] for t in (.5,.6,.7)]; ground = min(zs) - sp['stand']*L
    r = sp['legr']*L
    for i, (tp, dx, out) in enumerate(((sp['legs'][0], .16, .8), (sp['legs'][1], .0, 1.0), (sp['legs'][2], -.22, 1.1))):
        for sd, side in ((1,'L'), (-1,'R')):
            hw, hh = half(tp); hip = at(tp) + V((0, sd*hw*.5, -hh*.6))
            reach = L*sp['reach']*out
            knee = hip + V((dx*L*.4, sd*reach*.55, L*sp['stand']*.25))
            ankle = V((hip.x + dx*L*.75, hip.y + sd*reach*.9, ground + r*2.5))
            foot = V((ankle.x + dx*L*.12 + L*.04, ankle.y + sd*reach*.18, ground + r*.5))
            th = 1.0
            if i == 2 and sp.get('jump'):
                knee = hip + V((-L*.17, sd*L*.07, L*.27)); ankle = V((hip.x - L*.1, sd*L*.13, ground+r*2.5)); foot = ankle + V((L*.1, sd*L*.03, -r*2)); th = 1.8
            bn = f'leg{i}_{side}'
            c.tube([hip, lerp(hip, knee, .5), knee], [r*th, r*th*1.15, r*.8], legm, bn, sides=8 if not far else 3)
            c.tube([knee, lerp(knee, ankle, .5), ankle], [r*.75, r*.62, r*.5], legm, bn, sides=8 if not far else 3)
            c.tube([ankle, lerp(ankle, foot, .6)+V((0,0,r*.3)), foot], [r*.45, r*.36, r*.16], legm, bn, sides=6 if not far else 3)
            if not far:
                for j in range(1,6):
                    p = knee.lerp(ankle, j/6); c.tube([p, p + V((-r*.6, sd*r*1.4, -r*1.2))], [r*.16, r*.02], legm, bn, sides=3)
    an = sp.get('antenna')
    if an:
        for sd in (-1,1):
            p0 = hx + V((L*.03, sd*half(.95)[0]*.45, half(.95)[1]*.3))
            path = [p0 + V((an[0]*L*u, sd*an[1]*L*u, L*(an[2]*u - an[3]*u*u))) for u in (0,.15,.3,.5,.7,.85,1)]
            if sp.get('elbow'): path[3:] = [path[2] + V((an[0]*L*v, sd*an[1]*L*v*1.3, -L*.06*v*v)) for v in (.25,.45,.6,.75)]
            rad = [r*.45]*6 + [r*.4]
            if sp.get('club'): rad = [r*.35]*4 + [r*.45, r*.7, r*.45]
            c.tube(path, rad[:len(path)], legm, 'head', sides=6 if not far else 3)
    # wings
    wings = sp.get('wings', []); wm = None
    if wings:
        wm = mat(name+'_wing', wing_tex(name+'_wt', sp['tint'], sp['clear'], sp.get('stigma', 0)), rough=.28, alpha=True, glow=.03)
    roots = {}
    for j, (tp, ln, wd, sweep, restsw, lift) in enumerate(wings):
        for sd, side in ((1,'L'), (-1,'R')):
            hw, hh = half(tp); root = at(tp) + V((0, sd*hw*.45, hh*.85 + j*L*.004))
            out = V((-math.sin(math.radians(sweep)), sd*math.cos(math.radians(sweep)), 0))
            wing_mesh(c, wm, root, out, V((-math.cos(math.radians(sweep)), -sd*math.sin(math.radians(sweep)), 0)), ln*L, wd*L, f'wing{j}_{side}', far)
            roots[f'wing{j}_{side}'] = (root, sd, j, restsw - sweep, lift)
    if sp.get('shell'):     # wing cases of a beetle are the back of the photograph; a dark seam and ridges
        seam = mat(name+'_seam', col=(.003,.003,.003), rough=.5)
        if not far: c.tube([at(t) + V((0,0,half(t)[1]*1.005)) for t in np.linspace(.08,.55,12)], [L*.005]*12, seam, 'root', sides=5)
    if sp.get('tooth'):
        for i in range(7):
            a = math.radians(-66+22*i); p = hx + V((L*.06 + math.cos(a)*L*.06, math.sin(a)*L*.16, 0))
            c.tube([p - V((math.cos(a),math.sin(a),0))*L*.03, p + V((math.cos(a),math.sin(a),0))*L*.035], [L*.022, L*.002], legm, 'head', sides=6)
    glow = None
    if sp.get('glow'):
        gm = mat(name+'_glow', col=col((210,255,90)), rough=.4)
        bs = gm.node_tree.nodes['Principled BSDF']; bs.inputs['Emission Color'].default_value = (*col((200,255,70)),1); bs.inputs['Emission Strength'].default_value = 5.
        before = len(c.parts); hw, hh = half(.2)
        c.ball(at(.1) - V((0,0,hh*.35)), (L*.15, hw*1.02, hh*.9), gm, 'root', n=6 if far else 12)
        glow = c.parts.pop(before)
    bones = [('root', mid, mid + V((L*.15,0,0)), None), ('head', at(neck), at(neck) + V((L*.1,0,0)), 'root')]
    for i in range(3):
        for sd, side in ((1,'L'), (-1,'R')):
            hw, hh = half(sp['legs'][i]); h = at(sp['legs'][i]) + V((0, sd*hw*.5, -hh*.6)); bones.append((f'leg{i}_{side}', h, h + V((0, sd*L*.1, 0)), 'root'))
    for n_, (root, sd, j, rs, lift) in roots.items(): bones.append((n_, root, root + V((0, sd*L*.1, 0)), 'root'))
    c.finish(bones); c.ground = ground
    if glow:
        glow.name = c.name+'_glow'; glow.parent = c.arm; glow.modifiers.new('bones', 'ARMATURE').object = c.arm; c.glow = glow
        c.tris += sum(len(p.vertices)-2 for p in glow.data.polygons)
    hz = 2*math.pi
    def pose(rest=1., flap=0., step=0., amp=0., yaw=0., bob=0., pitch=0.):
        P = {'root': (Q(Y, -pitch), (0,0,bob)), 'head': (Q(Z, yaw), None)}
        for i in range(3):
            for sd, side in ((1,'L'), (-1,'R')):
                ph = step + (math.pi if (i + (sd > 0)) % 2 else 0)
                P[f'leg{i}_{side}'] = (Q(Z, -sd*14*amp*math.sin(ph)) @ Q(X, sd*(10*amp*max(0, math.cos(ph)) - 30*(1-rest))), None)
        for n_, (root, sd, j, rs, lift) in roots.items():
            th = (lift*rest + (1-rest)*(8 + 52*math.sin(flap - j*math.pi*.5*sp.get('phase', 0))))
            P[n_] = (Q(X, sd*th) @ Q(Z, sd*rs*rest), None, max(.001, 1-rest) if sp.get('hide') else 1.)
        return P
    c.action('idle', 90, lambda f: pose(yaw=14*((.2 < f/90 < .4)*1 - (.6 < f/90 < .8)*1), bob=L*.008*math.sin(f/90*hz*3)))
    c.action('walk', 24, lambda f: pose(step=hz*f/12, amp=1, bob=L*.012*math.sin(hz*f/6)))
    if wings or sp.get('shell') is None:
        c.action('fly', 24, lambda f: pose(0, hz*f/sp['fbeat'], amp=.1, step=1., bob=L*.05*math.sin(hz*f/24), pitch=sp.get('flypitch', 8)))
    return c

# ---------- pictures ----------
def frames(co, c, fd, seq, view, dist, focal, target, f0=0):
    f = f0
    for nm, count, stride in seq:
        if nm not in c.actions: continue
        c.use(nm); n = c.actions[nm][1]
        for k in range(count):
            shoot(co, f'{fd}/{f:03d}.jpg', view, dist, 480, 480, focal, target, 10, (k*stride) % n if nm != 'takeoff' else min(k, n)); f += 1
    return f
def single():
    sp = spec_of(C)[1]; kind = sp['kind']; make = {'fish': fish, 'butterfly': insect, 'moth': insect, 'bird': bird, 'bug': bug}[kind]
    c = make(C); far = make(C, True)
    size = sp.get('view') or sp['length' if kind in ('fish','bird','bug') else 'span']
    info = dict(creature=C, tris=c.tris, far_tris=far.tris, bones=len(c.arm.data.bones), size_m=size, actions={n: f for n, (a, f) in c.actions.items()})
    for x, suffix in ((c, ''), (far, '_far')):
        x.export(f'{OUT}/{C}{suffix}.glb', getattr(x, 'glow', None))
    print('INFO', json.dumps(info)); json.dump(info, open(f'{OUT}/{C}.json','w'))
    if not RENDER: return
    def hide(x, v):
        x.obj.hide_render = v
        if getattr(x, 'glow', None): x.glow.hide_render = v
    hide(far, True)
    co = scene((.10,.22,.27) if kind == 'fish' else (.36,.46,.55), 1.0)
    F = 800*3.1; fd = f'{OUT}/film_{C}'
    if FILM: os.makedirs(fd, exist_ok=True)
    if kind == 'fish':
        c.use('swim'); dd = size*3.4
        shoot(co, f'{OUT}/{C}_side.png', (0,-1,.06), dd, 800, 800, F*1.05, (-size*.09,0,0), 48)
        shoot(co, f'{OUT}/{C}_three.png', (.75,-.65,.25), dd, 800, 800, F*1.05, (0,0,0), 48)
        shoot(co, f'{OUT}/{C}_fly.png', (1,-.55,.12), size*2.2, 800, 800, F*1.05, (size*.2,0,0), 48)
        shoot(co, f'{OUT}/{C}_head.png', (.35,-1,.08), size*1.2, 700, 700, 700*3.0, (size*.28,0,0), 48)
        view = (.15,-1,.1); main = 'swim'
        if FILM: frames(co, c, fd, (('swim',48,1), ('turn',60,1)), (.55,-.75,.4), size*3.6, 480*2.9, (0,0,0))
    elif kind in ('butterfly','moth'):
        c.use('rest'); dd = size*3.4
        shoot(co, f'{OUT}/{C}_side.png', (-.001,0,1), dd, 800, 800, F, (0,0,0), 48, 0)
        shoot(co, f'{OUT}/{C}_three.png', (.35,-.55,.76), dd*1.2, 800, 800, F, (0,0,0), 48, 5)
        shoot(co, f'{OUT}/{C}_head.png', (.6,-.7,.35), size*1.1, 700, 700, 700*2.6, (size*.1,0,0), 48, 5)
        c.use('fly'); shoot(co, f'{OUT}/{C}_fly.png', (.5,-.8,.35), dd, 800, 800, F, (0,0,0), 48, 8)
        view = (.35,-.55,.76); main = 'fly'
        if FILM: frames(co, c, fd, (('fly',90,1), ('rest',30,3)), (.5,-.8,.35), size*4.0, 480*3.0, (0,0,0))
    else:
        bird_ = kind == 'bird'
        gz = c.ground; c.use('idle'); S.frame_set(0)
        zc = (gz + max(v.co.z for v in c.obj.data.vertices if abs(v.co.y) < size*.15))/2
        tg = (0, 0, zc); dd = size*(3.6 if bird_ else 4.2)
        if not bird_ and sp['plane'] == 'top':
            sidev, threev = (-.001,-.25,1), (.7,-.7,.55)
        else: sidev, threev = (0,-1,.08), (.72,-.65,.22)
        ground = mat(C+'_ground', col=col((120,112,98)), rough=.9)
        bpy.ops.mesh.primitive_plane_add(size=size*60, location=(0,0,gz - size*.002)); gp = bpy.context.object; gp.data.materials.append(ground)
        hf = F if bird_ else F*1.05
        shoot(co, f'{OUT}/{C}_side.png', sidev, dd, 800, 800, hf, tg, 48, 0)
        shoot(co, f'{OUT}/{C}_three.png', threev, dd, 800, 800, hf, tg, 48, 0)
        hp = c.arm.data.bones['head'].head_local
        shoot(co, f'{OUT}/{C}_head.png', (1,-.35,.12) if bird_ else (1,-.7,.6), size*1.3, 700, 700, 700*2.9 if bird_ else 700*2.2, (hp.x + size*.03, 0, hp.z + (size*.1 if bird_ else 0)), 48, 0)
        gp.hide_render = True
        if 'fly' in c.actions:
            c.use('fly'); sp_ = sp.get('span', size*1.4)
            shoot(co, f'{OUT}/{C}_fly.png', (.55,-.6,.6) if bird_ else (.5,-.6,.62), max(sp_, size)*2.6, 800, 800, F, (0,0,zc if not bird_ else 0), 48, 2)
            if bird_: shoot(co, f'{OUT}/{C}_below.png', (.25,-.3,-1), sp_*2.6, 800, 800, F, (0,0,0), 48, 4)
        view = threev; main = 'idle'; gp.hide_render = False
        if FILM:
            if bird_:
                f = frames(co, c, fd, (('idle',60,2), ('peck',36,1)), (.65,-.72,.22), size*4.2, 480*3.0, tg)
                f = frames(co, c, fd, (('takeoff',31,1),), (.4,-.9,.2), size*11, 480*3.0, (size*.5,0,size*.7), f)
                gp.hide_render = True
                frames(co, c, fd, (('fly',36,1), ('glide',24,2)), (.6,-.7,.4), sp['span']*3.2, 480*3.0, (0,0,0), f)
            else:
                f = frames(co, c, fd, (('idle',30,3), ('walk',36,1)), threev, size*4.6, 480*3.0, tg)
                gp.hide_render = True
                frames(co, c, fd, (('fly',36,1),), threev, size*6.5, 480*3.0, tg, f)
        gp.hide_render = True
    c.use(main)
    shoot(co, f'{OUT}/{C}_1m.png', view, 1.0, 320, 320, 960, (0,0,0), 48, 3)
    dist = 6.0 if kind == 'bird' else 3.0
    shoot(co, f'{OUT}/{C}_play.png', view, dist, 160, 160, 960, (0,0,0), 48, 3)
    hide(c, True); hide(far, False); far.use(main)
    shoot(co, f'{OUT}/{C}_far.png', view, dist, 160, 160, 960, (0,0,0), 48, 3)
single(); print('DONE', C)
