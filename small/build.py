# build.py: four small creatures by code. blender -b --factory-startup -P build.py -- <butterfly|fish|bird|cicada> [nofilm]
# All maps are painted by code, writes out/. Metres, +X forward, +Z up, right side is -Y.
import bpy, bmesh, sys, math, random, os, json
import numpy as np
from mathutils import Vector, Quaternion, geometry
C = sys.argv[sys.argv.index('--')+1]; FILM = 'nofilm' not in sys.argv
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = HERE+'/out'; os.makedirs(OUT, exist_ok=True)
random.seed(4); rng = np.random.default_rng(4); V = Vector
X, Y, Z = V((1,0,0)), V((0,1,0)), V((0,0,1))
bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene

# ---------- pictures and materials ----------
def photo(name):
    im = bpy.data.images.load(f'{HERE}/refs/{name}.jpg'); w, h = im.size
    a = np.empty(w*h*4, np.float32); im.pixels.foreach_get(a); return a.reshape(h, w, 4)[::-1].copy()   # top row first
def photo(H, W, col):
    a = np.ones((H, W, 4)); a[:,:,:3] = col; return a
def noise(H, W, cell):
    g = rng.random((H//cell+2, W//cell+2)); y = np.arange(H)/cell; x = np.arange(W)/cell
    r = np.array([np.interp(x, np.arange(g.shape[1]), row) for row in g])
    return np.array([np.interp(y, np.arange(g.shape[0]), r[:,i]) for i in range(W)]).T - .5
def inside(H, W, poly, soft=2.):
    yy, xx = np.mgrid[0:H, 0:W].astype(float); odd = np.zeros((H,W), bool); d = np.full((H,W), 1e9)
    for (x0,y0), (x1,y1) in zip(poly, poly[1:]+poly[:1]):
        if y0 != y1: odd ^= ((y0 > yy) != (y1 > yy)) & (xx < (x1-x0)*(yy-y0)/(y1-y0) + x0)
        dx, dy = x1-x0, y1-y0; t = np.clip(((xx-x0)*dx + (yy-y0)*dy)/(dx*dx+dy*dy+1e-9), 0, 1); d = np.minimum(d, np.hypot(xx-x0-t*dx, yy-y0-t*dy))
    return np.clip(.5 + np.where(odd, d, -d)/soft, 0, 1)
def stroke(T, pts, w, col, k=1., soft=1.5):
    H, W = T.shape[:2]
    for (x0,y0), (x1,y1) in zip(pts[:-1], pts[1:]):
        m = w + soft + 2
        x_ = slice(max(0,int(min(x0,x1)-m)), min(W,int(max(x0,x1)+m))); y_ = slice(max(0,int(min(y0,y1)-m)), min(H,int(max(y0,y1)+m)))
        gy, gx = np.mgrid[y_, x_]; dx, dy = x1-x0, y1-y0; t = np.clip(((gx-x0)*dx + (gy-y0)*dy)/(dx*dx+dy*dy+1e-9), 0, 1)
        a = np.clip((w - np.hypot(gx-x0-t*dx, gy-y0-t*dy))/soft + .5, 0, 1)[:,:,None]*k
        T[y_, x_, :3] = T[y_, x_, :3]*(1-a) + np.array(col)*a
def patch(T, poly, col, k=1., soft=2.):
    a = inside(T.shape[0], T.shape[1], poly, soft)[:,:,None]*k; T[:,:,:3] = T[:,:,:3]*(1-a) + np.array(col)*a
def dot(T, x, y, rx, ry, col, k=1.):
    patch(T, [(x+rx*math.cos(t), y+ry*math.sin(t)) for t in np.linspace(0, 6.283, 20)[:-1]], col, k, 3.)
def smooth(p, n=4):
    out = []; L = len(p)
    for i in range(L):
        a, b, c, d = (np.array(p[(i+j-1) % L], float) for j in range(4))
        for t in np.linspace(0, 1, n+1)[:-1]:
            out.append(tuple(.5*((2*b) + (c-a)*t + (2*a-5*b+4*c-d)*t*t + (3*b-a-3*c+d)*t**3)))
    return out
def image(name, a):
    h, w = a.shape[:2]; im = bpy.data.images.new(name, w, h, alpha=True)
    im.pixels.foreach_set(np.ascontiguousarray(np.clip(a[::-1], 0, 1), np.float32).ravel()); im.pack(); return im
def mat(name, img=None, col=(.5,.5,.5), rough=.5, metal=0., alpha=1., blend=False, coat=0.):
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; b = nt.nodes['Principled BSDF']
    b.inputs['Base Color'].default_value = (*col,1); b.inputs['Roughness'].default_value = rough; b.inputs['Metallic'].default_value = metal
    b.inputs['Alpha'].default_value = alpha; b.inputs['Coat Weight'].default_value = coat
    if img:
        t = nt.nodes.new('ShaderNodeTexImage'); t.image = img; t.extension = 'EXTEND'
        nt.links.new(t.outputs['Color'], b.inputs['Base Color'])
        if blend: nt.links.new(t.outputs['Alpha'], b.inputs['Alpha'])
    m.use_backface_culling = False
    if (blend or alpha < 1) and hasattr(m, 'surface_render_method'): m.surface_render_method = 'BLENDED'
    return m

# ---------- meshes, each with its bone weights ----------
PARTS = []
def mesh(name, verts, faces, m, bone='root', uv=None, smooth=True):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(v) for v in verts], [], faces); me.update()
    mats = m if isinstance(m, list) else [m]
    for x in mats: me.materials.append(x)
    lay = me.uv_layers.new(name='UVMap')
    for p in me.polygons:
        p.use_smooth = smooth
        for li in p.loop_indices:
            if uv: lay.data[li].uv = uv[me.loops[li].vertex_index]
    o = bpy.data.objects.new(name, me); S.collection.objects.link(o)
    W = {}
    for i, v in enumerate(verts):
        w = bone(V(v)) if callable(bone) else {bone: 1.}
        for b, x in w.items(): W.setdefault(b, []).append((i, x))
    for b, L in W.items():
        g = o.vertex_groups.new(name=b)
        for i, x in L: g.add([i], x, 'REPLACE')
    PARTS.append(o); return o
def tube(name, path, radii, m, bone='root', sides=6):
    path = [V(p) for p in path]; verts = []; faces = []
    for i, p in enumerate(path):
        d = (path[min(i+1, len(path)-1)] - path[max(i-1, 0)]).normalized()
        a = d.orthogonal().normalized(); b = d.cross(a)
        verts += [p + (a*math.cos(t) + b*math.sin(t))*radii[i] for t in (2*math.pi*k/sides for k in range(sides))]
    for i in range(len(path)-1):
        faces += [(i*sides+k, i*sides+(k+1)%sides, (i+1)*sides+(k+1)%sides, (i+1)*sides+k) for k in range(sides)]
    faces += [tuple(range(sides))[::-1], tuple(range((len(path)-1)*sides, len(path)*sides))]
    return mesh(name, verts, faces, m, bone)
def ball(name, c, r, m, bone='root', n=16, axis=None, bands=()):
    # bands: (half angle in degrees from axis, material slot)
    c = V(c); r = V(r) if hasattr(r, '__len__') else V((r,r,r)); verts = []; faces = []; ax = V(axis or (0,0,1)).normalized()
    q = V((0,0,1)).rotation_difference(ax)
    for i in range(n+1):
        t = math.pi*i/n
        for k in range(n*2):
            p = 2*math.pi*k/(n*2); d = q @ V((math.sin(t)*math.cos(p), math.sin(t)*math.sin(p), math.cos(t)))
            verts.append(c + V((d.x*r.x, d.y*r.y, d.z*r.z)))
    for i in range(n):
        faces += [(i*2*n+k, (i+1)*2*n+k, (i+1)*2*n+(k+1)%(2*n), i*2*n+(k+1)%(2*n)) for k in range(2*n)]
    o = mesh(name, verts, faces, m, bone)
    for j, p in enumerate(o.data.polygons):
        ang = 180*(j//(2*n)+.5)/n
        for lim, slot in bands:
            if ang < lim: p.material_index = slot; break
        else:
            if bands: p.material_index = len(o.data.materials)-1
    return o
def loft(name, secs, m, bone='root', n=28, uvf=None):
    # secs: (x, zbottom, ztop, halfwidth); v runs from the top (0) round
    verts = []; uv = []; faces = []
    for i, (x, zb, zt, w) in enumerate(secs):
        for k in range(n+1):
            a = 2*math.pi*k/n; p = V((x, w*math.sin(a), (zt+zb)/2 + (zt-zb)/2*math.cos(a)))
            verts.append(p); uv.append(uvf(p, i/(len(secs)-1), k/n) if uvf else (i/(len(secs)-1), k/n))
    for i in range(len(secs)-1):
        faces += [(i*(n+1)+k, i*(n+1)+k+1, (i+1)*(n+1)+k+1, (i+1)*(n+1)+k) for k in range(n)]
    return mesh(name, verts, faces, m, bone, uv)
def resample(pts, n):
    P = np.array(pts, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    t = np.linspace(0, d[-1], n); return np.stack([np.interp(t, d, P[:,i]) for i in range(P.shape[1])], 1)
def sheet(name, outline, step, to3d, W, H, m, bone):
    # a flat piece from an outline in picture pixels, filled with inner points so it can bend
    pts = [V(p) for p in outline]; edges = [(i, (i+1)%len(pts)) for i in range(len(pts))]
    if step:
        a = np.array(outline, float)
        for y in np.arange(a[:,1].min()+step/2, a[:,1].max(), step):
            for x in np.arange(a[:,0].min()+step/2, a[:,0].max(), step): pts.append(V((x, y)))
    v2, e2, f2, *_ = geometry.delaunay_2d_cdt(pts, edges, [list(range(len(outline)))], 1, 1e-5)
    return mesh(name, [to3d(p.x, p.y) for p in v2], [tuple(f) for f in f2], m, bone, [(p.x/W, 1-p.y/H) for p in v2])
def interp(table, x):
    a = np.array(sorted(table), float); return float(np.interp(x, a[:,0], a[:,1]))

# ---------- bones and moves ----------
ARM = None
def skeleton(bones):
    global ARM
    a = bpy.data.armatures.new(C); ARM = bpy.data.objects.new(C+'_bones', a); S.collection.objects.link(ARM)
    bpy.context.view_layer.objects.active = ARM; bpy.ops.object.mode_set(mode='EDIT')
    for n, h, t, p in bones:
        b = a.edit_bones.new(n); b.head = V(h); b.tail = V(t)
        if p: b.parent = a.edit_bones[p]
    bpy.ops.object.mode_set(mode='OBJECT')
    for pb in ARM.pose.bones: pb.rotation_mode = 'QUATERNION'
def rest(n): return ARM.data.bones[n].matrix_local.to_quaternion()
def turn(n, q, f, parent_turn=None):   # q is a turn in the creature's own axes
    r = rest(n); ARM.pose.bones[n].rotation_quaternion = r.inverted() @ q @ r
    ARM.pose.bones[n].keyframe_insert('rotation_quaternion', frame=f)
def shift(n, d, f):
    ARM.pose.bones[n].location = rest(n).inverted() @ V(d); ARM.pose.bones[n].keyframe_insert('location', frame=f)
def Q(axis, deg): return Quaternion(axis, math.radians(deg))
def finish():
    bpy.ops.object.select_all(action='DESELECT')
    for o in PARTS: o.select_set(True)
    bpy.context.view_layer.objects.active = PARTS[0]; bpy.ops.object.join(); o = PARTS[0]; o.name = C
    o.parent = ARM; o.modifiers.new('bones', 'ARMATURE').object = ARM; return o

# =================== butterfly ===================
def butterfly():
    H, W = 1024, 1000
    P0 = np.array((508., 452)); f = np.array((.205, -.979)); r = np.array((-f[1], f[0])); s = .000105
    def to3d(side):
        def g(px, py):
            d = np.array((px, py)) - P0; x = float(d@f)*s; y = float(d@r)*s
            return V((x, -side*y, .0016*min(1, abs(y)/.02) + (.0018 if py > 700 else 0)*0))
        return g
    fore = [(528,412),(590,400),(650,428),(700,455),(762,497),(815,550),(848,592),(858,640),(853,678),(838,700),(780,702),(700,718),(642,712),(603,690),(568,622),(535,520)]
    hind = [(515,440),(545,505),(565,560),(603,690),(652,724),(637,748),(610,760),(598,790),(572,798),(563,850),(553,915),(541,920),(537,858),(520,822),(490,812),(458,810),(457,782),(475,742),(488,690),(485,630),(502,545)]
    yel = (.93,.82,.42); blk = (.045,.038,.028); A = photo(H, W, yel)
    A[:,:,:3] += noise(H, W, 5)[:,:,None]*.10 + noise(H, W, 40)[:,:,None]*.08
    # forewing: dusted black base, bars on the front edge, broad dark border with a row of pale half moons
    patch(A, [(515,400),(580,405),(590,470),(560,540),(515,540)], blk, .88, 22)
    for bar in ([(600,395),(640,425),(615,490),(590,455)], [(665,432),(698,455),(665,505),(648,470)], [(722,465),(750,487),(722,520),(700,500)]): patch(A, bar, blk)
    patch(A, [(752,480),(830,548),(872,640),(868,700),(836,722),(700,732),(620,712),(585,655),(640,636),(700,640),(760,628),(800,632),(795,585),(770,535),(735,500)], blk)
    stroke(A, [(600,658),(680,668),(750,660),(815,655),(840,640)], 9, (.42,.38,.24), .6, 12)
    for x, y, rx in ((626,700,14),(668,703,15),(710,697,14),(748,688,12),(783,686,12),(813,682,11),(838,679,9),(830,636,8),(815,598,9),(795,560,10),(772,528,9)): dot(A, x, y, rx, 8, yel)
    for v in ([(540,470),(600,440),(660,450),(720,482)], [(540,480),(620,480),(700,505),(775,540)], [(545,490),(620,510),(700,545),(800,590)], [(545,500),(620,540),(700,580),(790,628)], [(545,510),(610,570),(670,620),(720,650)], [(545,520),(590,590),(620,640),(640,660)]): stroke(A, v, 2.6, blk, .95)
    # hind wing: black outer half with blue dusting, red eye spot, pale half moons, black tail
    patch(A, [(440,665),(500,650),(560,668),(600,668),(660,705),(660,740),(620,775),(590,805),(575,860),(560,935),(530,935),(528,850),(500,825),(448,825),(440,760)], blk)
    for v in ([(515,520),(560,600),(590,670)], [(512,525),(540,610),(550,668)], [(508,530),(520,610),(515,660)], [(505,530),(495,610),(480,655)]): stroke(A, v, 2.4, blk, .9)
    for x, y in ((515,702),(550,700),(585,698)):
        for i in range(70): dot(A, x+random.gauss(0,9), y+random.gauss(0,8), 2.2, 2.2, (.28,.45,.85), .85)
    dot(A, 470, 722, 23, 22, (.80,.22,.04)); stroke(A, [(450,705),(470,697),(490,706)], 4, (.45,.6,.95))
    for x, y in ((487,776),(534,788),(583,764),(622,735)):
        stroke(A, [(x-17,y-4),(x-6,y+9),(x+6,y+9),(x+17,y-4)], 5.5, yel)
    stroke(A, [(548,830),(549,880),(547,915)], 3, yel, .8)
    for y in range(395, 930, 3):                          # grain of the scales
        A[y,:,:3] *= .94
    fore = smooth(fore, 3); hind = smooth(hind, 3)
    wing = mat('wing', image('wing', A), rough=.6, coat=.05)
    skeleton([('root',(-.01,0,0),(.004,0,0),None), ('wing_R',(-.008,-.0025,.001),(.008,-.0025,.001),'root'), ('wing_L',(-.008,.0025,.001),(.008,.0025,.001),'root')])
    for side, n in ((1,'R'), (-1,'L')):
        # the photograph's right half serves both sides, mirrored
        sheet('fore'+n, fore, 22, to3d(side), W, H, wing, 'wing_'+n)
        g = to3d(side); sheet('hind'+n, hind, 22, lambda x, y: g(x, y) - V((0,0,.0003)), W, H, wing, 'wing_'+n)
    black = mat('black', col=(.012,.011,.01), rough=.75); cream = mat('cream', col=(.55,.45,.17), rough=.8); eye = mat('eye', col=(.02,.012,.008), rough=.08, coat=1)
    ball('thorax', (.0015,0,0), (.0062,.0031,.0031), black, n=12); ball('head', (.0087,0,.0003), (.0022,.0026,.0022), black, n=10)
    for sd in (-1,1): ball('eye', (.0095,sd*.0022,.0006), .0013, eye, n=10)
    sec = [(-.025,.0003),(-.022,.0017),(-.017,.0026),(-.011,.0027),(-.006,.0018),(-.003,.001)]
    loft('abdomen', [(x, -w-.0004, w-.0004, w) for x, w in sec], black, n=16)
    for sd in (-1,1):
        tube('stripe', [(x, sd*w*.93, -.0004+w*.36) for x, w in sec[1:5]], [.0002,.0006,.0006,.0003], cream)
        tube('stripe2', [(-.005,sd*.0022,.0022),(.002,sd*.0024,.0024),(.0075,sd*.0017,.0019)], [.0004,.0006,.0003], cream)
    hairs = [([],[]), ([],[])]
    for i in range(2600):
        t = random.uniform(-.021,.0095); a = random.uniform(0, 6.283)
        rad = interp(sec+[(0,.003),(.005,.0031),(.0095,.0022)], t)
        p = V((t, rad*math.sin(a), rad*math.cos(a))); d = V((random.uniform(-.9,-.2), math.sin(a), math.cos(a))).normalized()
        L = random.uniform(.0009,.0022); side = d.orthogonal().normalized()*.000045
        vs, fs = hairs[0 if random.random() < .45 else 1]; k = len(vs)
        vs += [p-side, p+side, p+d*L]; fs.append((k,k+1,k+2))
    mesh('hairD', hairs[1][0], hairs[1][1], black, smooth=False); mesh('hairL', hairs[0][0], hairs[0][1], cream, smooth=False)
    for sd in (-1,1):
        path = [(.0098,sd*.001,.0018),(.015,sd*.0036,.0055),(.021,sd*.0065,.0083),(.026,sd*.0088,.0092),(.0285,sd*.0102,.009),(.0298,sd*.0112,.0086)]
        tube('antenna', path, [.00022,.0002,.00018,.0004,.0006,.0002], black)
        for x, fx, fy in ((.006,.016,.009),(.001,.005,.013),(-.003,-.012,.011)):
            tube('leg', [(x,sd*.002,-.002),((x+fx)/2,sd*fy*.7,-.0035),((x+fx*1.3)/2,sd*fy*.9,-.008),(fx,sd*fy,-.0095)], [.0005,.00035,.00025,.00015], black)
    tube('tongue', [(.0102,0,-.0008),(.0118,0,-.002),(.0112,0,-.0033),(.01,0,-.0028),(.0104,0,-.002)], [.00025,.0002,.00016,.00013,.0001], black)
    def move(n):
        for fr in range(n+1):
            p = 2*math.pi*fr/12; a = 22 + 48*math.cos(p)
            turn('wing_R', Q(X,-a), fr); turn('wing_L', Q(X,a), fr); shift('root', (0,0,-.004*math.cos(p-.6)), fr)
    return dict(move=move, frames=24, size=.085, near=(.35,-.55,.76), pose=0, dist=3., bg=(.32,.42,.5))

# =================== gilt-head bream ===================
def fish():
    H, W = 577, 1024; s = .000359
    yy, xx = np.mgrid[0:H, 0:W].astype(float)
    at = [140, 185, 235, 285, 335, 385, 420]; T = np.stack([np.interp(yy, at, [c[i] for c in ((.14,.19,.20),(.28,.36,.38),(.55,.61,.62),(.74,.76,.75),(.84,.84,.80),(.90,.88,.82),(.88,.86,.80))]) for i in range(3)], 2)
    T += noise(H, W, 14)[:,:,None]*.12 + noise(H, W, 4)[:,:,None]*.07
    head = np.clip((215-xx)/50, 0, 1)[:,:,None]*np.clip((345-yy)/60, 0, 1)[:,:,None]; T = T*(1-head*.35)
    for k in range(9):                                        # thin dark lines along the flank
        T *= (1 - .10*np.clip(1-np.abs(yy - (200+k*19 + (xx-420)**2*(k-4)*.000055))/3, 0, 1)*np.clip((xx-270)/60,0,1))[:,:,None]
    # scales: staggered rows of half rounds
    cw, ch = 11., 8.; row = np.floor(yy/ch); u = ((xx + (row % 2)*cw/2) % cw)/cw - .5; v = (yy % ch)/ch
    rim = np.clip(1 - np.abs(np.sqrt(u*u*1.6 + (v-.15)**2*.6) - .55)*9, 0, 1)
    zone = (np.clip((xx-255)/40, 0, 1)*np.clip((780-xx)/40, 0, 1))
    T = T*(1 - .22*rim*zone)[:,:,None] + (.10*np.clip(.5-v, 0, 1)*zone)[:,:,None]
    T = np.dstack([T, np.ones((H,W))])
    patch(T, [(70,262),(105,238),(150,226),(200,226),(215,236),(190,244),(145,242),(105,256),(85,272)], (.86,.66,.16), .85, 10)
    patch(T, [(82,278),(110,262),(150,252),(200,252),(190,262),(140,266),(100,284)], (.06,.08,.09), .55, 12)
    dot(T, 258, 228, 22, 30, (.07,.06,.08), .8); dot(T, 250, 262, 12, 20, (.10,.07,.08), .5); dot(T, 252, 300, 9, 22, (.62,.24,.18), .55)
    stroke(T, [(250,180),(278,235),(272,300),(235,385)], 1.5, (.12,.12,.13), .6, 4)
    stroke(T, [(285,215),(380,195),(500,208),(640,262),(780,318)], 1.2, (.2,.24,.25), .6, 3)
    skin = mat('skin', image('skin', T), rough=.34, metal=.35, coat=.25)
    top = [(22,350),(40,300),(70,250),(120,200),(200,162),(300,137),(400,147),(500,173),(600,215),(700,274),(745,292),(790,299),(805,300)]
    bot = [(22,358),(40,378),(100,391),(200,402),(300,411),(450,414),(560,402),(640,382),(700,357),(745,352),(790,354),(805,355)]
    wid = [(22,2),(45,20),(100,36),(200,50),(320,54),(450,48),(560,34),(680,18),(750,9),(805,4)]
    wx = lambda px: (510-px)*s; wz = lambda py: (290-py)*s
    secs = []
    for px in np.r_[22, 28, 36, 48, 62, np.linspace(80, 805, 46)]:
        secs.append((wx(px), wz(interp(bot, px)), wz(interp(top, px)), interp(wid, px)*s))
    nb = 7; bx = [wx(p) for p in np.linspace(230, 830, nb)]
    def spine(p):
        t = np.interp(-p.x, [-x for x in bx], range(nb)); i = int(min(nb-2, t)); k = float(t-i)
        return {f's{i}': 1-k, f's{i+1}': k} if k > 0 else {f's{i}': 1.}
    skeleton([('root',(wx(120),0,0),(wx(230),0,0),None)] + [(f's{i}', (bx[i],0,0), (bx[i]-.03,0,0), f's{i-1}' if i else 'root') for i in range(nb)])
    loft('body', secs, skin, spine, n=36, uvf=lambda p, i, k: ((510-p.x/s)/W, 1-(290-p.z/s)/H))
    def fintex(name, col, rays):
        yv, xv = np.mgrid[0:256, 0:256]/255.; v = 1-yv
        ray = np.clip(1 - np.abs(((xv*rays) % 1) - .5)*7 - 0, 0, 1); ray = np.maximum(ray, ray*(1-v*.4))
        a = .62 + .35*ray + .15*(1-v); c = np.array(col)[None,None,:]*(1-.45*ray[:,:,None]) + .12*(v*(1-ray))[:,:,None]
        a = a*np.clip((1-v)*14 + ray*.9, 0, 1)
        return mat(name, image(name, np.dstack([c, np.clip(a,0,1)])), rough=.35, blend=True, coat=.2)
    def fin(name, base, edge, yb, ye, m, n=40, k=8, wave=0.):
        B = resample(base, n); E = resample(edge, n); vs = []; uv = []; fs = []
        for i in range(n):
            for j in range(k+1):
                t = j/k; p = B[i]*(1-t) + E[i]*t; y = yb[i if len(yb) > 1 else 0]*(1-t) + ye*t + wave*math.sin(i*1.9)*t
                q = V((wx(p[0]), y*s, wz(p[1]))); vs.append(q); uv.append((i/(n-1), j/k))
        for i in range(n-1): fs += [(i*(k+1)+j, i*(k+1)+j+1, (i+1)*(k+1)+j+1, (i+1)*(k+1)+j) for j in range(k)]
        mesh(name, vs, fs, m, spine, uv)
    fm = fintex('fin', (.30,.31,.33), 17); fy = fintex('finy', (.52,.44,.22), 13)
    fin('tail', [(755,292),(800,325),(755,360)], [(998,168),(955,235),(918,335),(940,420),(975,492)], [0], 0, fm)
    back = [(x, interp(top, x)+4) for x in range(255, 705, 15)]
    spiky = [(x+34, interp(top, x) - (34 if x < 600 else 28)*min(1,(x-240)/60) - (9 if (x//30) % 2 else -3)*(x < 470)) for x in range(255, 705, 8)]
    fin('dorsal', back, spiky, [0], 0, fm, n=57, k=5, wave=1.5)
    fin('anal', [(x, interp(bot, x)-4) for x in range(520, 700, 15)], [(565,432),(610,425),(660,405),(720,372)], [0], 0, fm, n=22, k=5)
    for sd in (-1,1):
        fin('pect', [(292,292),(300,345)], [(520,300),(430,345),(345,385)], [sd*interp(wid,295)*1.0], sd*88, fy, n=22)
        fin('pelv', [(305,398),(360,402)], [(425,500),(450,455),(455,425)], [sd*16], sd*38, fm, n=18, k=6)
    white = mat('eyew', col=(.55,.52,.40), rough=.06, metal=.5, coat=1); pup = mat('pupil', col=(.004,.004,.006), rough=.03, coat=1); rimm = mat('rim', col=(.06,.06,.05), rough=.2)
    for sd in (-1,1):
        w = interp(wid, 130)*s
        ball('eye', (wx(132), sd*(w-.0045), wz(272)), (.0108,.0075,.0108), [pup, white, rimm], spine, n=24, axis=(0,sd,0), bands=((30,0),(62,1),(180,2)))
        tube('mouth', [(wx(23),0,wz(353)), (wx(52),sd*interp(wid,52)*s*.92,wz(358)), (wx(100),sd*interp(wid,100)*s*.98,wz(362))], [.0012,.0015,.0004], rimm, spine, sides=8)
    def move(n):
        for fr in range(n+1):
            p = 2*math.pi*fr/24
            for i in range(nb):
                turn(f's{i}', Q(Z, (.6+1.1*i)*math.sin(p - i*.75) - (.6+1.1*(i-1))*math.sin(p-(i-1)*.75)*(i > 0)), fr)
    return dict(move=move, frames=24, size=.37, near=(.12,-1,.12), pose=0, dist=3., bg=(.05,.2,.25))

# =================== barn swallow ===================
def bird():
    n = 1024; yv, xv = np.mgrid[0:512, 0:n].astype(float); along = xv/(n-1); ang = (yv/511); ang = 1-ang   # image row top = v 1
    side = np.abs(((ang+.5) % 1) - .5)*2    # 0 on the back, 1 under the belly
    xw = .064 - along*(.064+.048)
    def sm(a, b, t): return np.clip((t-a)/(b-a), 0, 1)
    back = np.array((.035,.06,.16)); cream = np.array((.86,.72,.55)); red = np.array((.52,.17,.05)); dark = np.array((.04,.05,.11))
    wob = noise(512, n, 9) + noise(512, n, 3)*.6
    def blend(T, col, m): return T*(1-m[:,:,None]) + col*m[:,:,None]
    T = np.tile(back, (512,n,1))
    T = blend(T, cream, sm(.5,.6, side + wob*.1))
    T = blend(T, dark, sm(.5,.6,side)*sm(.020,.027,xw)*sm(.040,.034,xw))             # breast band
    T = blend(T, red, sm(.48,.6,side+wob*.06)*sm(.033,.038,xw))                       # throat
    T = blend(T, red, sm(.35,.25,side)*sm(.049,.054,xw))                              # forehead
    T = T*(1 + wob[:,:,None]*.25)
    feat = (np.sin(xv*.55 + np.sin(yv*.21)*3)*np.sin(yv*.5))*.06; T = T*(1+feat[:,:,None])
    bodym = mat('body', image('body', np.dstack([T, np.ones((512,n))])), rough=.72)
    sec = [(.064,.0045,.004,.0042),(.060,-.0005,.0115,.0085),(.052,-.007,.0165,.0125),(.043,-.01,.017,.0128),(.033,-.012,.0135,.0118),(.022,-.018,.0145,.0152),(.006,-.021,.015,.0172),(-.012,-.018,.013,.0155),(-.028,-.011,.01,.011),(-.04,-.005,.007,.0072),(-.048,-.001,.004,.003)]
    xs = np.linspace(-.048,.064,44)[::-1]; a = np.array(sorted(sec))
    secs = [(x, float(np.interp(x,a[:,0],a[:,1])), float(np.interp(x,a[:,0],a[:,2])), float(np.interp(x,a[:,0],a[:,3]))) for x in xs]
    def feather_tex(name, base, edge, spot=False):
        yv, xv = np.mgrid[0:128, 0:512].astype(float); t = xv/511; w = (yv/127 - .5)*2          # t root->tip, w across
        half = np.clip(np.minimum(t*9+.25, ((1.001-t)*3.2)**.55), 0, 1)*np.where(w < 0, .8, 1.)
        notch = (np.sin(xv*.11)+np.sin(xv*.047+2))*.03*(t > .5)
        al = np.clip((half-notch - np.abs(w))*30, 0, 1)
        barbs = np.sin((xv - np.abs(w)*90)*.9)*.5+.5
        col = np.array(base)*(1-np.abs(w)[:,:,None]) + np.array(edge)*np.abs(w)[:,:,None]
        col = col*(.85 + .3*barbs[:,:,None]); col = np.where((np.abs(w) < .045)[:,:,None]*(t[:,:,None] < .93), np.array((.16,.13,.11)), col)
        if spot: d = np.clip(1.4 - (((t-.52)/.09)**2 + ((w-.35)/.42)**2), 0, 1)[:,:,None]; col = col*(1-d) + .88*d
        return mat(name, image(name, np.dstack([col, al])), rough=.42, blend=True, coat=.15)
    prim = feather_tex('prim', (.035,.04,.07), (.05,.05,.07)); cov = feather_tex('cov', (.03,.055,.15), (.05,.085,.22))
    tailm = feather_tex('tail', (.03,.04,.08), (.04,.05,.1)); spot = feather_tex('tails', (.03,.04,.08), (.04,.05,.1), True)
    under = feather_tex('under', (.42,.28,.18), (.55,.41,.29))
    def feather(name, root, d, L, w, m, bone, lift=0., narrow=1.):
        root = V(root); d = V(d).normalized(); sidev = Z.cross(d).normalized(); N = 12; vs = []; uv = []; fs = []
        for i in range(N+1):
            t = i/N; k = 1 - (1-narrow)*min(1, max(0, (t-.45)*3))
            p = root + d*L*t + Z*(lift - .06*L*t*t)
            for j, c in enumerate((-.5, 0, .5)): vs.append(p + sidev*c*w*k + Z*(w*.07 if j == 1 else 0)); uv.append((t, j/2))
        for i in range(N): fs += [(i*3+j, (i+1)*3+j, (i+1)*3+j+1, i*3+j+1) for j in range(2)]
        mesh(name, vs, fs, m, bone, uv)
    bones = [('root',(-.01,0,0),(.02,0,0),None), ('head',(.032,0,.002),(.056,0,.004),'root'), ('tail',(-.042,0,.002),(-.07,0,.002),'root')]
    J = {}
    for sd, nm in ((1,'R'), (-1,'L')):
        J[nm] = [V((.012,-sd*.012,.007)), V((.000,-sd*.036,.008)), V((.016,-sd*.058,.008)), V((.010,-sd*.080,.008))]
        bones += [(f'arm{nm}', J[nm][0], J[nm][1], 'root'), (f'fore{nm}', J[nm][1], J[nm][2], f'arm{nm}'), (f'hand{nm}', J[nm][2], J[nm][3], f'fore{nm}')]
    skeleton(bones)
    loft('body', secs, bodym, lambda p: {'head': 1.} if p.x > .036 else ({'head': .5, 'root': .5} if p.x > .028 else {'root': 1.}), n=40, uvf=lambda p, i, k: (i, 1-k))
    horn = mat('horn', col=(.012,.01,.01), rough=.3, coat=.4); eye = mat('eye', col=(.006,.004,.003), rough=.03, coat=1); legm = mat('leg', col=(.09,.05,.04), rough=.6)
    for nm, dz, top in (('upper',.0048,.0018), ('lower',.0030,-.0012)):
        loft(nm, [(.062,dz-.002+min(0,top),dz+.0018,.0048),(.067,dz-.0012,dz+.0012,.0026),(.0735,dz-.0002,dz+.0002,.0002)], horn, 'head', n=10)
    for sd in (-1,1):
        ball('eye', (.050,sd*.0105,.0085), .0032, eye, 'head', n=12)
        tube('leg', [(-.006,sd*.007,-.018),(-.002,sd*.008,-.026),(-.008,sd*.009,-.028)], [.0013,.0009,.0007], legm)
        for dx, dy in ((.008,.002),(.007,-.004),(-.007,0)):
            tube('toe', [(-.008,sd*.009,-.028),(-.008+dx,sd*(.009+dy),-.0295)], [.0007,.0002], legm)
    for sd, nm in ((1,'R'), (-1,'L')):
        S0, E0, Wr, Hd = J[nm]; out = V((0,-sd,0))
        def dirn(deg): a = math.radians(deg); return V((-math.cos(a), -sd*math.sin(a), 0))
        for i in range(9):                       # primaries, fanned along the hand; the outer ones longest
            t = i/8; feather('prim', Wr.lerp(Hd, t), dirn(14 + 66*t**1.15), .052 + .052*t**.8, .0125 - .004*t, prim, f'hand{nm}', lift=-.0004*i)
        for i in range(10):                      # secondaries and inner ones along the arm
            t = i/9; r = S0.lerp(E0, t*2) if t < .5 else E0.lerp(Wr, t*2-1)
            feather('sec', r, dirn(-2 + 14*t), .040 + .006*math.sin(math.pi*t), .0135, prim, f'arm{nm}' if t < .5 else f'fore{nm}', lift=.0002*i - .003)
        for row, (L, dz, back) in enumerate(((.027,.0022,.000), (.017,.0040,.0025))):
            for i in range(11 + row*3):
                t = i/(10 + row*3); r = S0.lerp(E0, t*2) if t < .5 else E0.lerp(Wr, t*2-1)
                feather('cov', r + V((back,0,0)), dirn(2+12*t), L, .0105 - row*.002, cov, f'arm{nm}' if t < .5 else f'fore{nm}', lift=dz + .00006*i)
            for i in range(6):
                t = i/6; feather('hcov', Wr.lerp(Hd, t) + V((back,0,0)), dirn(18+55*t), L*1.05, .0085 - row*.0015, cov, f'hand{nm}', lift=dz - .00008*i)
        for i in range(12):                      # lining under the wing
            t = i/11; r = S0.lerp(E0, t*2) if t < .5 else E0.lerp(Wr, t*2-1)
            feather('lin', r, dirn(3+12*t), .022, .010, under, f'arm{nm}' if t < .5 else f'fore{nm}', lift=-.0048 - .00005*i)
        tube('edge', [S0, E0, Wr, Hd], [.0048,.0034,.0026,.0012], cov_solid, f'arm{nm}') if False else None
        solid = bpy.data.materials.get('edge') or mat('edge', col=(.012,.02,.06), rough=.5)
        tube('edgeA', [S0, E0], [.0048,.0034], solid, f'arm{nm}'); tube('edgeF', [E0, Wr], [.0034,.0026], solid, f'fore{nm}'); tube('edgeH', [Wr, Hd], [.0026,.0008], solid, f'hand{nm}')
        for i in range(6):                       # tail, outer feather a long thin streamer
            t = i/5; a = math.radians(2 + 22*t); L = [.040,.042,.046,.052,.061,.108][i]
            feather('tailf', (-.040, -sd*.0012*i, .004 - .0004*i), (-math.cos(a), -sd*math.sin(a), 0), L, .0095, spot if 0 < i < 5 else tailm, 'tail', narrow=.22 if i == 5 else 1.)
        for i in range(5):
            feather('tcov', (-.026, -sd*.0022*i, .0095 - .001*i), (-1, -sd*.07*i, -.08), .03, .009, cov, 'tail')
    def pose(fr, flap, fold):
        for sd, nm in ((1,'R'), (-1,'L')):
            up = -sd*(8 + 34*math.cos(flap))*(1-fold)
            turn(f'arm{nm}', Q(X, up) @ Q(Z, -sd*68*fold), fr)
            turn(f'fore{nm}', Q(Z, sd*118*fold) @ Q(X, -sd*14*math.sin(flap)*(1-fold)), fr)
            turn(f'hand{nm}', Q(Z, -sd*(132*fold + 4)) @ Q(X, -sd*24*math.sin(flap)*(1-fold)), fr)
        turn('tail', Q(Y, 4*math.sin(flap)*(1-fold)), fr); shift('root', (0,0,.005*math.sin(flap+.4)*(1-fold)), fr)
    def move(n):
        for fr in range(n+1):
            fold = min(1, max(0, (fr-24)/10)); pose(fr, 2*math.pi*fr/12, fold)
    return dict(move=move, frames=36, size=.30, near=(.45,-.62,.62), pose=3, dist=6., bg=(.42,.55,.72), extra={'folded': 36})

# =================== cicada ===================
def cicada():
    H, W = 768, 1024; s = .00005
    P0 = np.array((270., 300)); f = np.array((-.92, -.392)); f /= np.linalg.norm(f); r = np.array((-f[1], f[0]))
    def uvz(x, y):   # picture place of a point of the creature seen from above
        d = f*(x/s) - r*(y/s); p = P0 + d; return (float(p[0])/W, 1-float(p[1])/H)
    A = photo(H, W, (.085,.075,.055)); A[:,:,:3] += noise(H, W, 7)[:,:,None]*.09 + noise(H, W, 3)[:,:,None]*.06
    oc = (.52,.42,.17); mid = lambda t: (270-92*t*1.9, 300-39*t*1.9)
    for pts, w in (([(205,215),(235,250),(232,290),(205,325),(190,365)], 5), ([(240,245),(280,268),(325,290)], 7), ([(215,330),(255,325),(280,350),(285,375)], 7), ([(240,300),(280,305),(305,300)], 4),
                   ([(150,235),(185,222),(200,250)], 5), ([(140,300),(165,290),(185,315),(160,345)], 5), ([(165,255),(195,275),(190,300)], 4), ([(112,262),(130,285),(120,305)], 3), ([(330,300),(355,330),(340,385)], 6)):
        stroke(A, pts, w, oc, .9, 5)
    stroke(A, [(262,192),(240,235),(200,285),(178,375)], 4, (.40,.36,.22), .85, 4)
    skin = mat('skin', image('skin', A), rough=.62, coat=.08)
    yy, xx = np.mgrid[0:256, 0:256]/255.
    band = (np.sin(xx*math.pi*2*8) > .72)[:,:,None]; T = np.where(band, np.array((.25,.19,.09)), np.array((.055,.042,.03))) + (rng.random((256,256))-.5)[:,:,None]*.06
    abd = mat('abd', image('abd', np.dstack([T, np.ones((256,256))])), rough=.45, coat=.25)
    dark = mat('dark', col=(.035,.028,.02), rough=.4, coat=.3); tawny = mat('tawny', col=(.23,.17,.08), rough=.45, coat=.2); eye = mat('eye', col=(.07,.055,.04), rough=.12, coat=1)
    wid = [(.0092,.0001),(.0090,.0018),(.0082,.0033),(.0068,.0043),(.0052,.0038),(.0032,.0048),(.0004,.0052),(-.003,.0044),(-.006,.004),(-.010,.0031),(-.0135,.0018),(-.016,.0002)]
    lift = .0048
    def sec(x):
        w = interp(wid, x); return (x, lift - w*.55, lift + w*.62, w)
    loft('front', [sec(x) for x in np.linspace(.0092, -.0026, 34)], skin, n=32, uvf=lambda p, i, k: uvz(p.x, p.y))
    for i, (a, b) in enumerate(zip(np.linspace(-.0026,-.0154,8)[:-1], np.linspace(-.0026,-.0154,8)[1:])):
        secs = [sec(a), sec((a*2+b)/3), sec((a+b*2)/3), sec(b)]
        secs = [(x, zb*1+0, zt*1 - (.00035 if j == 3 else 0), w*(1 if j < 3 else .9)) for j, (x, zb, zt, w) in enumerate(secs)]
        loft(f'seg{i}', secs, abd, n=24, uvf=lambda p, t, k: ((i+t)/8, k))
    for sd in (-1,1):
        ball('eye', (.0063,sd*.0045,lift+.001), (.0014,.0012,.0013), eye, n=14)
        tube('feeler', [(.008,sd*.0022,lift+.0012),(.0098,sd*.0033,lift+.002),(.012,sd*.0046,lift+.0024)], [.00017,.0001,.00004], dark)
    for i, y in enumerate((-.0008,0,.0008)): ball('ocellus', (.0072-abs(y), y, lift+.0025), .00028, mat(f'oc{i}', col=(.25,.04,.02), rough=.1, coat=1), n=6)
    tube('beak', [(.0085,0,lift-.002),(.006,0,lift-.0035),(-.001,0,lift-.0032)], [.0008,.0005,.0002], dark)
    # wing: veins traced from the photograph, drawn by code on a clear membrane
    WT = np.zeros((H,W,4)); WT[:,:,:3] = (.62,.60,.52); WT[:,:,3] = .13
    def line(pts, w, col=(.09,.07,.045), a=.95):
        for (x0,y0), (x1,y1) in zip(pts[:-1], pts[1:]):
            x_ = slice(int(min(x0,x1)-w-2), int(max(x0,x1)+w+3)); y_ = slice(int(min(y0,y1)-w-2), int(max(y0,y1)+w+3))
            gy, gx = np.mgrid[y_, x_]; dx, dy = x1-x0, y1-y0; t = np.clip(((gx-x0)*dx + (gy-y0)*dy)/(dx*dx+dy*dy+1e-9), 0, 1)
            k = np.clip(w - np.hypot(gx-x0-t*dx, gy-y0-t*dy) + .5, 0, 1)[:,:,None]
            WT[y_, x_] = WT[y_, x_]*(1-k) + np.array((*col, a))*k
    out = [(298,208),(400,210),(500,232),(600,265),(700,315),(800,385),(870,445),(900,495),(862,518),(780,512),(700,497),(600,462),(520,412),(430,342),(360,272),(305,228)]
    line(out+[out[0]], 2.2, (.2,.19,.12))
    line([(300,214),(420,224),(520,250),(600,283)], 4.5, (.42,.40,.22))
    veins = [[(300,215),(420,240),(520,290),(640,330),(760,390),(850,460),(885,492)], [(300,218),(400,268),(520,325),(612,405),(700,448),(790,505),(855,514)],
             [(300,222),(390,300),(500,370),(610,440),(700,492)], [(300,226),(380,318),(470,388),(560,448)], [(520,290),(600,300),(700,345),(800,415),(875,478)],
             [(520,325),(640,380),(750,440),(840,505)], [(400,268),(520,300),(610,340),(690,405),(775,455),(830,500)], [(390,300),(450,310),(520,360)]]
    for v in veins: line(v, 2.3)
    line([(600,268),(640,330),(612,405),(620,470)], 2.4); line([(700,317),(690,405),(700,448),(712,498)], 1.8)
    line([(480,232),(520,290),(520,325),(500,370),(470,388),(465,375)], 1.7)
    loop = [(460,372),(560,432),(660,470),(760,492),(840,498),(880,488),(860,452),(780,388),(690,327),(610,285)]
    line(loop, 1.8)
    for a_, b_ in zip(resample(loop, 22), resample([(448,388),(560,458),(680,506),(780,520),(860,524),(905,498),(880,440),(790,368),(700,305),(620,262)], 22)): line([tuple(a_), tuple(b_)], 1.2)
    for c_ in ((640,296),(690,404),(752,398),(826,436),(612,408),(700,447),(790,470),(850,490)):
        line([c_, (c_[0]+9, c_[1]+7)], 6, (.08,.06,.04), .8)
    wm = mat('wing', image('wing', WT), rough=.12, blend=True, coat=.6)
    bones = [('root',(-.004,0,lift),(.004,0,lift),None)]
    legs = []
    for sd in (-1,1):
        for k, (hx, fx, fy) in enumerate(((.0055,.0135,.0085), (.0025,.002,.012), (-.0005,-.0095,.0105))):
            n = f'{k}{"R" if sd < 0 else "L"}'; hip = V((hx, sd*.0025, lift-.0022)); foot = V((fx, sd*fy, 0)); L1, L2 = .0072, .0082
            legs.append((n, hip, foot, L1, L2, sd, k))
    def knee(hip, foot, L1, L2, sd):
        d = foot-hip; D = min(d.length, (L1+L2)*.999); u = d.normalized(); a = (L1*L1 - L2*L2 + D*D)/(2*D); h = math.sqrt(max(0, L1*L1-a*a))
        up = V((0, sd*.35, 1)); up = (up - u*up.dot(u)).normalized(); return hip + u*a + up*h
    for n, hip, foot, L1, L2, sd, k in legs:
        kn = knee(hip, foot, L1, L2, sd); bones += [('a'+n, hip, kn, 'root'), ('b'+n, kn, foot, 'a'+n)]
    for sd, nm in ((1,'R'), (-1,'L')): bones.append((f'wing{nm}', (.0005,-sd*.0032,lift+.0028), (-.006,-sd*.0032,lift+.0028), 'root'))
    skeleton(bones)
    for n, hip, foot, L1, L2, sd, k in legs:
        kn = knee(hip, foot, L1, L2, sd)
        tube('coxa', [hip + V((0,-sd*.0012,.001)), hip], [.0012,.0009], dark)
        tube('femur', [hip, hip.lerp(kn,.4), kn], [.00075,.00095 if k == 0 else .00072,.00045], dark, 'a'+n, sides=8)
        tube('femline', [hip.lerp(kn,.15)+V((0,0,.0006)), hip.lerp(kn,.85)+V((0,0,.00055))], [.00028,.0002], tawny, 'a'+n)
        low = kn.lerp(foot,.82) + V((0,0,.0002)); toe = foot + V((.0012 if k == 0 else -.0008, sd*.0006, .00012))
        tube('tibia', [kn, low], [.00045,.00028], tawny, 'b'+n); tube('tarsus', [low, foot + V((0,0,.00015)), toe], [.0003,.00022,.00008], dark, 'b'+n)
        for c_ in (-1,1): tube('claw', [toe, toe + V((.0004*c_, sd*.0004, -.00012))], [.00008,.00002], dark, 'b'+n)
    for sd, nm in ((1,'R'), (-1,'L')):
        def w3(px, py, sd=sd, sc=1., dz=0.):
            d = np.array((px,py)) - np.array((300.,215)); d = d*sc; p = np.array((300.,215)) + d - P0
            x = float(p@f)*s; y = float(p@r)*s          # positive = the creature's right
            # the wings roof over the back: high at the middle, falling outward
            z = lift + .0042 - max(0, y)*.55 + dz - max(0, -x-.008)*.12
            return V((x, -sd*y, z + (0 if sd > 0 else .00012)))
        sheet('forew'+nm, out, 24, w3, W, H, wm, f'wing{nm}')
        sheet('hindw'+nm, out, 40, lambda a, b, w3=w3: w3(a, b, sc=.62, dz=-.0007), W, H, wm, f'wing{nm}')
    foot_log = {}
    def move(n):
        T_ = 16; stride = .0048; speed = stride/(T_*.5)
        for fr in range(n+1):
            body = speed*fr; shift('root', (body, 0, .00018*math.sin(fr*4*math.pi/T_)), fr)
            bob = V((body, 0, .00018*math.sin(fr*4*math.pi/T_)))
            for nm in 'RL': turn(f'wing{nm}', Q(X, 0), fr)
            for nn, hip, foot, L1, L2, sd, k in legs:
                group = (k + (sd > 0)) % 2; ph = fr/T_ + .5*group; c = math.floor(ph); u = ph - c
                plant = lambda cc: foot.x + speed*T_*(cc - .5*group) + stride*.5
                if u < .5: wx_, wz_ = plant(c), 0.
                else:
                    t = (u-.5)*2; e = t*t*(3-2*t); wx_ = plant(c) + (plant(c+1)-plant(c))*e; wz_ = .0016*math.sin(math.pi*t)
                tgt = V((wx_, foot.y, wz_)) - bob
                kn = knee(hip, tgt, L1, L2, sd); k0 = knee(hip, foot, L1, L2, sd)
                d1 = (k0-hip).rotation_difference(kn-hip); turn('a'+nn, d1, fr)
                d2 = (foot-k0).rotation_difference(tgt-kn); turn('b'+nn, d1.inverted() @ d2, fr)
                if u < .5: foot_log.setdefault((nn, c), []).append(ARM.pose.bones['b'+nn].name and (wx_, (tgt-hip).length/(L1+L2)))
    def slip():
        return dict(max_slide_mm=max(max(v[0] for v in L)-min(v[0] for v in L) for L in foot_log.values())*1000, max_reach=max(v[1] for L in foot_log.values() for v in L))
    return dict(move=move, frames=32, size=.044, near=(.3,-.5,.8), pose=0, dist=1.5, bg=(.45,.42,.34), ground=True, slip=slip)

D = dict(butterfly=butterfly, fish=fish, bird=bird, cicada=cicada)[C]()
obj = finish()
N = D['frames']; S.frame_start = 0; S.frame_end = N-1; S.render.fps = 24
D['move'](N)
info = dict(creature=C, tris=sum(len(p.vertices)-2 for p in obj.data.polygons), bones=len(ARM.data.bones))
if 'slip' in D: info.update(D['slip']())
def export(path, o, anim=True):
    bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); ARM.select_set(True)
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', use_selection=True, export_animations=anim)
export(f'{OUT}/{C}.glb', obj)
# far version for swarms and shoals: same bones and maps, triangles cut down
far = obj.copy(); far.data = obj.data.copy(); S.collection.objects.link(far)
bpy.context.view_layer.objects.active = far; bpy.ops.object.select_all(action='DESELECT'); far.select_set(True)
S.frame_set(D['pose'])
mod = far.modifiers.new('cut', 'DECIMATE'); mod.ratio = min(1, dict(butterfly=600, fish=900, bird=1200, cicada=600)[C]/info['tris'])
bpy.ops.object.modifier_move_to_index(modifier='cut', index=0); bpy.ops.object.modifier_apply(modifier='cut')
info['far_tris'] = sum(len(p.vertices)-2 for p in far.data.polygons); export(f'{OUT}/{C}_far.glb', far)
far.hide_render = True
print('INFO', json.dumps(info)); json.dump(info, open(f'{OUT}/{C}.json','w'))

# ---------- pictures ----------
S.render.engine = 'CYCLES'; S.cycles.device = 'CPU'; S.cycles.samples = 32; S.cycles.transparent_max_bounces = 24
S.render.threads_mode = 'FIXED'; S.render.threads = 4
w = bpy.data.worlds.new('w'); S.world = w; w.use_nodes = True; bg = w.node_tree.nodes['Background']
bg.inputs[0].default_value = (*D['bg'],1); bg.inputs[1].default_value = .9
S.view_settings.view_transform = 'Standard'
def sun(e, d):
    l = bpy.data.lights.new('s','SUN'); l.energy = e; l.angle = .2; o = bpy.data.objects.new('s', l); S.collection.objects.link(o)
    o.rotation_euler = V(d).to_track_quat('Z','Y').to_euler()
sun(3.2, (.3,-.6,.75)); sun(1.0, (-.6,.5,.4))
cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); S.collection.objects.link(co); S.camera = co; cam.sensor_width = 36
def shoot(path, direction, dist, res, frame, focal_px, target=(0,0,0), samples=32, who=None):
    d = V(direction).normalized(); co.location = V(target) + d*dist; co.rotation_euler = d.to_track_quat('Z','Y').to_euler()
    cam.lens = 36*focal_px/res; cam.clip_start = dist*.02; cam.clip_end = dist*20
    S.render.resolution_x = S.render.resolution_y = res; S.cycles.samples = samples
    S.frame_set(frame); S.render.filepath = path; S.render.image_settings.file_format = 'PNG'; bpy.ops.render.render(write_still=True)
if D.get('ground'):
    g = 64; c = (np.indices((g,g)).sum(0) % 2)[:,:,None]; gi = image('chk', np.dstack([np.where(c, .42, .3)*np.ones((g,g,3)), np.ones((g,g))]))
    gm = mat('gm', gi, rough=.9); me = bpy.data.meshes.new('g'); q = 1.2
    me.from_pydata([(-q,-q,-.00015),(q,-q,-.00015),(q,q,-.00015),(-q,q,-.00015)], [], [(0,1,2,3)]); me.materials.append(gm)
    u = me.uv_layers.new(name='UVMap')
    for i, t in enumerate(((0,0),(1,1),(1,1),(0,1))): u.data[i].uv = t
    u.data[1].uv = (1,0)
    for i, t in enumerate(((0,0),(8,0),(8,8),(0,8))): u.data[i].uv = t
    gm.node_tree.nodes['Image Texture'].extension = 'REPEAT'; go = bpy.data.objects.new('g', me); S.collection.objects.link(go)
size = D['size']; P = D['pose']
def frame_at(res, fill): return res*fill*1.0    # focal in pixels for a distance of one body size
tz = (0,0,.003) if C == 'cicada' else ((-.025,0,0) if C == 'bird' else (0,0,0))
fp = lambda res: res*3.0/1.0
shoot(f'{OUT}/{C}_near.png', D['near'], size*3.4, 900, P, 900*3.2, tz, 48)
shoot(f'{OUT}/{C}_top.png', (0,0,1) if C != 'fish' else (0,-1,0), size*3.4, 900, 6 if C == 'butterfly' else P, 900*3.2, tz, 32)
close = dict(butterfly=((.012,0,.001),(.7,-.6,.4),.075), fish=((.12,0,.005),(.3,-1,.1),.3), bird=((.045,0,.005),(.6,-.8,.25),.18), cicada=((.005,0,.005),(.8,-.5,.5),.05))[C]
shoot(f'{OUT}/{C}_close.png', close[1], close[2], 900, P, 900*2.4, close[0], 48)
shoot(f'{OUT}/{C}_play.png', D['near'], D['dist'], 240, P, 960, tz, 48)
for nm, fr in D.get('extra', {}).items(): shoot(f'{OUT}/{C}_{nm}.png', (.2,-1,.25), size*3.4, 900, fr, 900*3.2, (0,0,0), 32)
obj.hide_render = True; far.hide_render = False
shoot(f'{OUT}/{C}_far.png', D['near'], D['dist'], 240, P, 960, tz, 24)
obj.hide_render = False; far.hide_render = True
if FILM:
    fd = f'{OUT}/film_{C}'; os.makedirs(fd, exist_ok=True)
    d = (.25,-.75,.6) if C == 'cicada' else D['near']
    t = (.007,0,.003) if C == 'cicada' else tz
    for fr in range(N): shoot(f'{fd}/{fr:03d}.png', d, size*(4.3 if C == 'cicada' else 3.6), 480, fr, 480*3.2, t, 12)
print('DONE', C)
