"""family.py - builds many different pieces of one family: python tools/family.py <family> <first seed> <count> [--out DIR] [--only-test]
For each seed: DIR/<family>_<seed>.glb, _light.glb (LOD1, LOD2 and a collision hull UCX_...), a picture of the whole and one from 1 m; and one report DIR/report_<first>.json.
Every piece is tested by tools/gate.py from its FILE, as single models are. One process for many pieces: Blender starts only once."""
import sys, os, json, time, math, runpy, io, contextlib
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(R, 'tools'))
import bpy, bmesh
from mathutils import Vector, Matrix
import parts as p
a = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else sys.argv[1:]
OUT = os.path.abspath(a[a.index('--out')+1]) if '--out' in a else os.path.join(R, 'results', a[0]); quick = '--only-test' in a
fam, first, count = a[0], int(a[1]), int(a[2]); F = json.load(open(os.path.join(R, 'families', fam, 'family.json'), encoding='utf8')); os.makedirs(OUT, exist_ok=True)
make = runpy.run_path(os.path.join(R, 'families', fam, 'build.py'))['make']; rep = []

def lighter(o, share, name):
    c = o.copy(); c.data = o.data.copy(); bpy.context.scene.collection.objects.link(c); d = c.modifiers.new('d', 'DECIMATE'); d.ratio = share; d.use_collapse_triangulate = True
    me = bpy.data.meshes.new_from_object(c.evaluated_get(bpy.context.evaluated_depsgraph_get())); c.modifiers.clear(); c.data = me; c.name = name; me.name = name; return c
def hull(o, name):
    """convex, 42 directions: the outermost point of each"""
    g = (1+5**.5)/2; bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1); D = [v.co.copy() for v in bm.verts]; bm.free(); V = [v.co for v in o.data.vertices]; pts = {tuple(max(V, key=d.dot)) for d in D}
    bm = bmesh.new(); [bm.verts.new(q) for q in pts]; r = bmesh.ops.convex_hull(bm, input=bm.verts[:]); bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context='VERTS')
    return p.obj(bm, name, o.data.materials[0])
def save(objs, f):
    for o in bpy.context.scene.objects: o.select_set(o in objs)
    bpy.ops.export_scene.gltf(filepath=f, export_format='GLB', use_selection=True, export_apply=True, export_yup=True)
def pictures(n):
    sc = bpy.context.scene; o = next(x for x in sc.objects if x.type == 'MESH'); V = [o.matrix_world @ Vector(c) for c in o.bound_box]; lo = Vector([min(v[i] for v in V) for i in range(3)]); hi = Vector([max(v[i] for v in V) for i in range(3)]); c = (lo+hi)/2; r = (hi-lo).length/2
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.use_denoising = True; sc.cycles.seed = 1; sc.view_settings.view_transform = 'AgX'; sc.render.image_settings.file_format = 'JPEG'; sc.render.image_settings.quality = 88
    if os.environ.get('PROPS_THREADS'): sc.render.threads_mode = 'FIXED'; sc.render.threads = int(os.environ['PROPS_THREADS'])
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; b = next(x for x in w.node_tree.nodes if x.type == 'BACKGROUND'); b.inputs[0].default_value = (.75, .85, 1, 1); b.inputs[1].default_value = .55
    s = bpy.data.objects.new('s', bpy.data.lights.new('s', 'SUN')); s.data.energy = 3.2; s.data.angle = .03; s.data.color = (1, .94, .84); s.rotation_euler = (math.radians(50), 0, -.75); sc.collection.objects.link(s)
    cam = bpy.data.objects.new('c', bpy.data.cameras.new('c')); cam.data.clip_start = .01; sc.collection.objects.link(cam); sc.camera = cam
    me = bpy.data.meshes.new('fl'); me.from_pydata([(-40, -40, 0), (40, -40, 0), (40, 40, 0), (-40, 40, 0)], [], [(0, 1, 2, 3)]); fl = bpy.data.objects.new('fl', me); fl.location.z = lo.z-.0005; me.materials.append(p.material('floor', (.42, .40, .37), .95)); sc.collection.objects.link(fl)
    def shot(f, pos, look, fov, px, sam): cam.location = pos; cam.rotation_euler = (look-pos).to_track_quat('-Z', 'Y').to_euler(); cam.data.angle = math.radians(fov); sc.render.resolution_x = sc.render.resolution_y = px; sc.cycles.samples = sam; sc.render.filepath = f; bpy.ops.render.render(write_still=True)
    d = r/math.sin(math.radians(16)); shot(f'{OUT}/{n}_whole.jpg', c+Vector((-.42, -1, .42)).normalized()*d, c, 34, 400, 12)
    k = F.get('near', 1.0); t = Vector((c.x, lo.y, min(c.z+(hi.z-lo.z)*.22, 1.25))); q = Vector((-.38, -1, .55 if hi.z < .9 else .12)).normalized()*k; shot(f'{OUT}/{n}_near.jpg', t+q, t, 40, 640, 16)

for seed in range(first, first+count):
    n = f'{fam}_{seed:03d}'; t0 = time.time(); bad = []; e = dict(name=n, seed=seed)
    try:
        p.fresh(); o, opt = make(seed); low = min(v.co.z for v in o.data.vertices); o.data.transform(Matrix.Translation((0, 0, -low))); o.name = o.data.name = n; e['options'] = opt
        p.uv_metres(o); o.data.shade_smooth(); o.data.set_sharp_from_angle(angle=math.radians(35)); save([o], f'{OUT}/{n}.glb')
        S = [max(v.co[i] for v in o.data.vertices)-min(v.co[i] for v in o.data.vertices) for i in range(3)]; mats = [m.name for m in o.data.materials]; tri = sum(len(q.vertices)-2 for q in o.data.polygons)
        for i in range(3):
            if not F['size_from'][i] <= S[i] <= F['size_to'][i]: bad.append(f'size in {"xyz"[i]} is {S[i]:.3f}, allowed {F["size_from"][i]} to {F["size_to"][i]}')
        for m in set(mats)-set(F['materials']): bad.append('material '+m+' is not in the order')
        L = [lighter(o, s, f'{n}_LOD{i+1}') for i, s in enumerate(F['light'])]; H = hull(o, f'UCX_{n}_00'); e['light'] = [len(x.data.polygons) for x in L]; e['hull'] = len(H.data.polygons); save(L+[H], f'{OUT}/{n}_light.glb')
        T = dict(name=n, size=S, tolerance=.01, triangles=F['triangles'], max_piece_gap=F['max_piece_gap'], parts=[dict(name=n, origin_check=F['origin_check'], materials=mats)]); f = f'{OUT}/_{n}.json'; json.dump(T, open(f, 'w')); t1 = time.time()
        old = sys.argv; sys.argv = ['gate', f, f'{OUT}/{n}.glb', '--no-pictures']; q = io.StringIO()
        try:
            with contextlib.redirect_stdout(q): runpy.run_path(os.path.join(R, 'tools', 'gate.py'), run_name='__main__')
        except SystemExit: pass
        finally: sys.argv = old
        g = json.load(open(f'{OUT}/report.json', encoding='utf8')); assert g['name'] == n; bad += g['faults']; os.remove(f'{OUT}/report.json'); os.remove(f)
        e.update(triangles=g['triangles'], size_m=g['size_m'], megabytes=g['megabytes'], pieces=g['parts'][n]['pieces']); t2 = time.time()
        if not quick: pictures(n)
        e['seconds'] = [round(x, 1) for x in (t1-t0, t2-t1, time.time()-t2)]
    except Exception as x: bad.append(f'{type(x).__name__}: {x}'); 
    e['result'] = 'FAIL' if bad else 'PASS'; e['faults'] = bad; rep.append(e); print(n, e['result'], e.get('triangles'), e.get('options'), e.get('seconds'), *bad[:3], flush=True)
    t = json.dumps(rep, indent=1, default=str); f = f'{OUT}/report_{first:03d}.json'; open(f+'.part', 'w', encoding='utf8').write(t); os.replace(f+'.part', f)
print('FAMILY', fam, sum(e['result'] == 'PASS' for e in rep), 'of', len(rep), 'PASS')
