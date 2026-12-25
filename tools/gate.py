"""gate.py - tests a finished .glb against its order and takes the pictures. It reads the FILE again, not what the builder had in memory.
python tools/gate.py task.json model.glb [--samples 32] [--no-pictures]     (or: blender -b --factory-startup --python-exit-code 1 -P tools/gate.py -- ...)
Tests: holes, edges with more than two faces, faces inside out, loose pieces that float, triangles, size in metres, origin, names of parts and materials, UV.
Writes report.json and sheet.jpg (front, right, back, left, eye height with a grey figure of 1.75 m, and one from above) beside the model. A PASS says nothing about beauty: look at the sheet."""
import sys, os, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree
A = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else sys.argv[1:]
T = json.load(open(A[0], encoding='utf8')); GLB = os.path.abspath(A[1]); OUT = os.path.dirname(GLB)
SAMPLES = int(A[A.index('--samples')+1]) if '--samples' in A else 32
bad, note = [], []
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=GLB)
sc = bpy.context.scene; bpy.context.view_layer.update()
objs = {o.name: o for o in sc.objects if o.type == 'MESH'}
want = {p['name']: p for p in T['parts']}
for n in want.keys() - objs.keys(): bad.append(f'part {n} is missing')
for n in objs.keys() - want.keys(): bad.append(f'part {n} is not in the order')
near = T.get('max_piece_gap', 0.002); tol = T.get('tolerance', 0.03)
def rnd(v): return [round(float(x), 4) for x in v]
def span(vs): return Vector(min(v[i] for v in vs) for i in range(3)), Vector(max(v[i] for v in vs) for i in range(3))
def size_test(what, got, order):
    for ax, g, w in zip('xyz', got, order or []):
        if w is not None and abs(g-w) > w*tol: bad.append(f'{what}: size in {ax} is {g:.3f} m, ordered {w:.3f} m')
rep, total, all_pts = {}, 0, []
for n, o in objs.items():
    bm = bmesh.new(); bm.from_mesh(o.data); bm.transform(o.matrix_world)
    tris = sum(len(f.verts)-2 for f in bm.faces); total += tris
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)      # the file splits points along seams; that is no hole
    flat = [f for f in bm.faces if f.calc_area() < 1e-12]
    hole = sum(e.is_boundary for e in bm.edges); many = sum(len(e.link_faces) > 2 for e in bm.edges); wire = sum(e.is_wire for e in bm.edges)
    # pieces
    seen, pieces = set(), []
    for f in bm.faces:
        if f in seen: continue
        st, P = [f], []; seen.add(f)
        while st:
            x = st.pop(); P.append(x)
            for e in x.edges:
                for y in e.link_faces:
                    if y not in seen: seen.add(y); st.append(y)
        pieces.append(P)
    inside = 0; info = []
    for P in pieces:
        vs = list({v for f in P for v in f.verts}); lo, hi = span([v.co for v in vs]); c = (lo+hi)/2; vol = 0
        ix = {v: i for i, v in enumerate(vs)}; tri = []
        for f in P:
            q = f.verts[:]
            for k in range(1, len(q)-1): tri.append((ix[q[0]], ix[q[k]], ix[q[k+1]])); vol += (q[0].co-c).dot((q[k].co-c).cross(q[k+1].co-c))/6
        inside += vol < 0; co = [v.co.copy() for v in vs]; info.append((lo, hi, co, BVHTree.FromPolygons(co, tri)))
    # does every piece touch the rest? start with the biggest
    order = sorted(range(len(info)), key=lambda i: -(info[i][1]-info[i][0]).length); held = set(order[:1])
    if want.get(n, {}).get('origin_check', {}).get('foot') and info:   # what stands on the floor by itself does not float
        ground = min(x[0].z for x in info); held |= {i for i in order if info[i][0].z-ground < 0.003}
    todo = [i for i in order if i not in held]
    def touch(a, b):
        if any(a[0][i]-near > b[1][i] or b[0][i]-near > a[1][i] for i in range(3)): return False
        if a[3].overlap(b[3]): return True
        for x, y in ((a, b), (b, a)):
            if any(y[3].find_nearest(v, near)[0] is not None for v in x[2]): return True
            # one piece wholly inside the other (a peg in a post): look along a line, odd number of walls = inside
            q, k = x[2][0], 0; d = Vector((0.0123, 0.0456, 1)).normalized()
            while k < 200:
                h = y[3].ray_cast(q, d)
                if h[0] is None: break
                k += 1; q = h[0]+d*1e-6
            if k % 2: return True
        return False
    grown = True
    while grown and todo:
        grown = False
        for i in list(todo):
            if any(touch(info[i], info[j]) for j in held): held.add(i); todo.remove(i); grown = True
    lo, hi = span([v.co for v in bm.verts]) if bm.verts else (Vector(), Vector())
    if hole: bad.append(f'{n}: hole, {hole} open edges')
    if many: bad.append(f'{n}: {many} edges with more than two faces')
    if wire: bad.append(f'{n}: {wire} edges without a face')
    if len(flat) > 0.002*max(1, len(bm.faces)): bad.append(f'{n}: {len(flat)} faces without area')
    if inside: bad.append(f'{n}: {inside} of {len(pieces)} pieces are inside out')
    if todo: bad.append(f'{n}: {len(todo)} pieces float, the first near {rnd((info[todo[0]][0]+info[todo[0]][1])/2)}')
    if not o.data.uv_layers: bad.append(f'{n}: no UV map')
    mats = [m.name if m else None for m in o.data.materials]
    if not mats or None in mats: bad.append(f'{n}: faces without a material')
    w = want.get(n, {})
    for m in set(mats)-set(w.get('materials', mats)): bad.append(f'{n}: material {m} is not in the order')
    for m in set(w.get('materials', []))-set(mats): bad.append(f'{n}: material {m} is missing')
    # each part is tested about its own origin
    org = o.matrix_world.translation; c = w.get('origin_check', {}); bot = lo.z-org.z; mid = (lo+hi)/2-org
    if c.get('foot') and abs(bot) > 0.003: bad.append(f'{n}: origin, the lowest point lies at {bot:.3f}, not at 0')
    if 'bottom' in c and abs(bot-c['bottom']) > 0.01: bad.append(f'{n}: origin, the lowest point lies at {bot:.3f}, ordered {c["bottom"]:.3f}')
    if c.get('centre_xy') and max(abs(mid.x), abs(mid.y)) > 0.01: bad.append(f'{n}: origin, the middle lies at {mid.x:.3f} {mid.y:.3f}')
    p = T.get('place', {}).get(n, [0, 0, 0])
    if (org-Vector(p)).length > 0.01: bad.append(f'{n}: stands at {rnd(org)}, ordered {p}')
    size_test(n, hi-lo, w.get('size'))
    L = T.get('limits') or {}
    def width(z0, z1):   # greatest width across Z in a slab, seen from 36 sides: [narrowest, widest]
        q = [v.co-org for v in bm.verts if z0 <= v.co.z-org.z <= z1]
        if len(q) < 3: return None
        W = [max(v.x*math.cos(a)+v.y*math.sin(a) for v in q)-min(v.x*math.cos(a)+v.y*math.sin(a) for v in q) for a in [math.pi*k/36 for k in range(36)]]; return min(W), max(W)
    if L.get('grip_width'):
        z0, z1 = L['grip_from_to']; s = [width(z0+(z1-z0)*k/8, z0+(z1-z0)*(k+1)/8) for k in range(8)]; s = [x for x in s if x]
        g = (min(x[0] for x in s), max(x[1] for x in s)) if s else (0, 0)
        if g[0] < L['grip_width'][0]*0.95 or g[1] > L['grip_width'][1]*1.05: bad.append(f'{n}: the grip is {g[0]:.3f} to {g[1]:.3f} m wide, ordered {L["grip_width"]}')
    if L.get('thickest'):
        h = (hi.z-lo.z)/40; s = [width(lo.z-org.z+h*k, lo.z-org.z+h*(k+1)) for k in range(40)]; g = max((x[1] for x in s if x), default=0)
        if not L['thickest'][0]*0.95 <= g <= L['thickest'][1]*1.05: bad.append(f'{n}: the thickest place is {g:.3f} m, ordered {L["thickest"]}')
    rep[n] = dict(triangles=tris, size_m=rnd(hi-lo), lowest_z=round(bot, 4), pieces=len(pieces), open_edges=hole, edges_over_two_faces=many, inside_out=inside, floating=len(todo), materials=mats)
    all_pts += [lo, hi]; bm.free()
lo, hi = span(all_pts) if all_pts else (Vector(), Vector())
size_test('everything', hi-lo, T.get('size'))
a, b = T.get('triangles', [0, 10**9])
if not a <= total <= b: bad.append(f'{total} triangles, ordered {a} to {b}')

def pictures():
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = SAMPLES; sc.cycles.use_denoising = True; sc.cycles.seed = 1
    if os.environ.get('PROPS_THREADS'): sc.render.threads_mode = 'FIXED'; sc.render.threads = int(os.environ['PROPS_THREADS'])
    sc.render.resolution_x, sc.render.resolution_y = 640, 640; sc.render.image_settings.file_format = 'PNG'; sc.view_settings.view_transform = 'AgX'
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; bg = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND'); bg.inputs[0].default_value = (0.75, 0.85, 1, 1); bg.inputs[1].default_value = 0.55
    sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN')); sun.data.energy = 3.2; sun.data.angle = 0.03; sun.data.color = (1, 0.94, 0.84); sc.collection.objects.link(sun)
    cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); sc.collection.objects.link(cam); sc.camera = cam; cam.data.clip_start = 0.01
    def plain(name, col):
        m = bpy.data.materials.new(name); m.use_nodes = True; b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = 0.95; return m
    c = (lo+hi)/2; r = (hi-lo).length/2; held = T.get('eye', {}).get('held')
    grp = [o for o in sc.objects if o.type == 'MESH']
    me = bpy.data.meshes.new('floor'); me.from_pydata([(-60, -60, 0), (60, -60, 0), (60, 60, 0), (-60, 60, 0)], [], [(0, 1, 2, 3)]); fl = bpy.data.objects.new('floor', me); fl.location.z = lo.z-(0.25*r if held else 0.0005); me.materials.append(plain('floor', (0.42, 0.40, 0.37))); sc.collection.objects.link(fl)
    files = []
    def shot(name, pos, look, fov, lightyaw):
        cam.location = pos; cam.rotation_euler = (Vector(look)-Vector(pos)).to_track_quat('-Z', 'Y').to_euler(); cam.data.angle = math.radians(fov)
        sun.rotation_euler = (math.radians(50), 0, lightyaw); f = os.path.join(OUT, f'_{name}.png'); sc.render.filepath = f; bpy.ops.render.render(write_still=True); files.append(f)
    d = r/math.sin(math.radians(17.5))*1.02
    for i, name in enumerate(('front', 'right', 'back', 'left')):
        t = -math.pi/2+i*math.pi/2; shot(name, c+Vector((math.cos(t)*d, math.sin(t)*d, d*0.12)), c, 35, t+math.pi/2-0.7)
    shot('above', c+Vector((-0.45, -0.62, 0.64)).normalized()*d, c, 35, -0.7)
    # eye height 1.65 m, 60 degrees, a figure of 1.75 m beside it; carried things are lifted to the hand
    if held:
        for o in grp: o.location.z += 1.05
        fl.location.z = 0; bpy.context.view_layer.update(); c = c+Vector((0, 0, 1.05))
    fig = plain('figure', (0.55, 0.55, 0.57)); x = lo.x-0.45
    for rad, z0, z1 in ((0.17, 0, 1.45), (0.11, 1.50, 1.75)):
        bpy.ops.mesh.primitive_cylinder_add(radius=rad, depth=z1-z0, location=(x, c.y, (z0+z1)/2)); bpy.context.object.data.materials.append(fig)
    e = T.get('eye', {}).get('distance', 2.0); shot('eye', Vector((c.x+0.25*e, lo.y-e, 1.65)), c, 60, -0.7)
    import numpy as np
    S = np.ones((1280, 1920, 4), np.float32)
    for k, f in enumerate([files[0], files[1], files[5], files[2], files[3], files[4]]):
        im = bpy.data.images.load(f); im.colorspace_settings.name = 'Non-Color'; p = np.empty(640*640*4, np.float32); im.pixels.foreach_get(p); p = p.reshape(640, 640, 4)
        y = 640 if k < 3 else 0; q = (k % 3)*640; S[y:y+640, q:q+640] = p; S[y:y+640, q:q+2] = 1; S[y:y+2, q:q+640] = 1
    im = bpy.data.images.new('sheet', 1920, 1280); im.colorspace_settings.name = 'Non-Color'; S[..., 3] = 1; im.pixels.foreach_set(S.ravel()); im.file_format = 'JPEG'; im.filepath_raw = os.path.join(OUT, 'sheet.jpg'); im.save()
    for f in files: os.remove(f)
    flat = [round(float(S[y:y+640, q:q+640, :3].std()), 4) for y in (640, 0) for q in (0, 640, 1280)]
    if min(flat) < 0.02: bad.append(f'a picture is empty: {flat}')
    note.append('sheet.jpg, upper row: front, right, eye height; lower row: back, left, above')
old = os.path.join(OUT, 'sheet.jpg')
if os.path.exists(old): os.remove(old)
if '--no-pictures' not in A and objs: pictures()
json.dump(dict(name=T['name'], result='FAIL' if bad else 'PASS', faults=bad, triangles=total, size_m=rnd(hi-lo), megabytes=round(os.path.getsize(GLB)/1e6, 2), parts=rep, blender=bpy.app.version_string, notes=note), open(os.path.join(OUT, 'report.json'), 'w', encoding='utf8'), indent=1)
for x in bad: print('GATE fault:', x)
print(f'GATE {"FAIL" if bad else "PASS"} {T["name"]}: {total} triangles, {" x ".join(f"{x:.3f}" for x in hi-lo)} m, {len(objs)} parts', flush=True)
sys.exit(1 if bad else 0)
