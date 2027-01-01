"""blender -b -P scene.py -- <folder> clay|full [views] : shape.npz + tex/*.png -> post.glb and pictures r_*.png. The pictures of `full` are taken from the exported glb."""
import bpy, sys, math, os, time, numpy as np
from mathutils import Vector as V
a = sys.argv[sys.argv.index('--')+1:]; D, MODE = a[0].rstrip('/')+'/', a[1]; VIEWS = a[2].split(',') if len(a) > 2 else ['whole', '45', 'top', 'rope', 'iron']; RAYS = int(os.environ.get('RAYS', 64)); RES = int(os.environ.get('RES', 1400)); t0 = time.time()
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; clay = MODE == 'clay'; GLB = D+'post.glb'
def mat(name, tex, color=(.5, .5, .5), rough=.7, metal=0):
    m = bpy.data.materials.new(name); m.use_nodes = True; n = m.node_tree.nodes; L = m.node_tree.links.new; p = n['Principled BSDF']
    if clay or tex is None: p.inputs['Base Color'].default_value = (.42, .40, .38, 1) if clay else (*color, 1); p.inputs['Roughness'].default_value = .8 if clay else rough; return m
    def img(s, nc):
        t = n.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(D+f'tex/{tex}_{s}.png')
        if nc: t.image.colorspace_settings.name = 'Non-Color'
        return t
    L(img('c', 0).outputs[0], p.inputs['Base Color']); nm = n.new('ShaderNodeNormalMap'); L(img('n', 1).outputs[0], nm.inputs['Color']); L(nm.outputs[0], p.inputs['Normal']); q = n.new('ShaderNodeSeparateColor'); L(img('r', 1).outputs[0], q.inputs[0]); L(q.outputs['Green'], p.inputs['Roughness'])
    if tex == 'iron': L(q.outputs['Blue'], p.inputs['Metallic'])
    return m
def mesh(name, v, f, uv, m, smooth=True):
    "uv per corner"
    me = bpy.data.meshes.new(name); v = v.reshape(-1, 3).astype(np.float32); f = f.astype(np.int32); me.vertices.add(len(v)); me.vertices.foreach_set('co', v.ravel()); k = f.shape[1]; me.loops.add(f.size); me.polygons.add(len(f)); me.loops.foreach_set('vertex_index', f.ravel()); me.polygons.foreach_set('loop_start', np.arange(0, f.size, k, dtype=np.int32)); me.update(calc_edges=True)
    u = me.uv_layers.new(name='UVMap'); u.data.foreach_set('uv', uv.astype(np.float32).ravel()); me.materials.append(m); me.polygons.foreach_set('use_smooth', np.full(len(f), smooth)); me.update(); o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); print('MESH', name, len(f)*(k-2), 'triangles', flush=True); return o
def quads(r, c, wrap=False):
    i = np.arange(r-1)[:, None]*c; j = np.arange(c if wrap else c-1)[None]; j2 = (j+1) % c; return np.stack([i+j, i+j2, i+c+j2, i+c+j], -1).reshape(-1, 4)
def quv(u, v):
    "u, v as (rows, cols+1) grids -> per corner"
    g = np.stack(np.broadcast_arrays(u, v), -1); return np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]], -2).reshape(-1, 4, 2)
def build():
    Q = np.load(D+'shape.npz'); W, E, RO, I = mat('M_Oak', 'oak'), mat('M_EndGrain', 'end'), mat('M_Hemp', 'hemp'), mat('M_Iron', 'iron'); FI = mat('M_Fibre', None, (.50, .40, .24), .75)
    s = Q['side']; r, c = s.shape[:2]; su = Q['side_u'].copy(); su[-1] = su[0]+1; O = [mesh('post_side', s, quads(r, c, True), quv(su[None], Q['side_v'][:, None]), W)]
    h = Q['head']; r, c = h.shape[:2]; HS = float(Q['HS']); hu = np.concatenate([h, h[:, :1]], 1); O.append(mesh('post_head', h, quads(r, c, True), quv(hu[..., 0]/HS+.5, hu[..., 1]/HS+.5), E))
    st = Q['strands']; kp = Q['strand_keep']; K, ns, nr = st.shape[:3]; LT = float(Q['rope_len']); NR, SEG = ROWS
    for k in range(3):
        f = quads(ns, nr); b = kp[k]; b = (b[:-1, :-1] | b[1:, 1:]).ravel(); i = np.arange(ns-1); pos = k*LT+(i+.0)/(ns-1)*LT; row = np.floor(pos/SEG); u0 = (pos-row*SEG)/SEG; du = LT/(ns-1)/SEG; y = np.arange(nr-1)/(nr-1); dy = 1/(nr-1); pad = .03; fv = lambda q: (row[:, None]+pad+(1-2*pad)*q)/NR
        u = np.broadcast_to(u0[:, None], (ns-1, nr-1)); uv = np.stack([np.stack([u, fv(y[None])], -1), np.stack([u, fv(y[None]+dy)], -1), np.stack([u+du, fv(y[None]+dy)], -1), np.stack([u+du, fv(y[None])], -1)], -2).reshape(-1, 4, 2); uv[..., 0] = np.minimum(uv[..., 0], .99999)
        O.append(mesh(f'rope_{k}', st[k], f[b], uv[b], RO))
        for q in (0, -1):                            # the end under the twine: closed
            e = st[k][q]; v = np.concatenate([e[:-1], e[:-1].mean(0)[None]]); n = len(v)-1; f = np.stack([np.arange(n), np.full(n, n), (np.arange(n)+1) % n], -1); O.append(mesh(f'rope_cap_{k}{q}', v, f, np.tile([[.1, .5/NR], [.104, .5/NR], [.102, .52/NR]], (n, 1)).reshape(-1, 3, 2), RO))
    for kind, m in (('yarn', RO), ('twine', RO), ('hair', FI)): uv = Q[kind+'_uv'].copy(); O.append(mesh(kind, Q[kind+'_v'], Q[kind+'_f'], uv[Q[kind+'_f']], m))
    b = Q['band']; r, c = b.shape[:2]; v0 = .02; bu, bv = np.broadcast_arrays(Q['band_u'][:, None], v0+Q['band_v'][None]*BV); f = quads(r, c)[:, ::-1]; uv = quv(bu, bv)[:, ::-1]; O.append(mesh('iron_band', b, f, uv, I))
    for j in (0, r-1): idx = np.arange(c-1) if j == 0 else np.arange(c-1)[::-1]; v = np.concatenate([b[j][idx], b[j][:-1].mean(0)[None]]); n = len(v)-1; O.append(mesh(f'iron_end_{j}', v, np.stack([np.arange(n), (np.arange(n)+1) % n, np.full(n, n)], -1), np.tile([[.5, .1], [.504, .1], [.502, .12]], (n, 1)).reshape(-1, 3, 2), I))
    N = Q['nails']
    for i, q in enumerate(N): r, c = q.shape[:2]; cx = (i+.5)/len(N); ang = np.linspace(0, 2*math.pi, c); rad = np.linspace(0, 1, r)[:, None]; O.append(mesh(f'nail_{i}', q, quads(r, c), quv(cx+.0105*rad*np.cos(ang), .80+.082*rad*np.sin(ang)), I))
    bpy.ops.object.select_all(action='DESELECT')
    for o in O: o.select_set(True)
    bpy.context.view_layer.objects.active = O[0]; bpy.ops.object.join(); o = bpy.context.object; o.name = o.data.name = 'mooring_post'
    import bmesh; bm = bmesh.new(); bm.from_mesh(o.data); print('ALL', sum(len(f.verts)-2 for f in bm.faces), 'triangles'); bm.free(); return o
ROWS = (int(os.environ.get('NR', 20)), 1.0); BV = .55
if MODE == 'full' and os.environ.get('SKIP') != '1' or clay: build()
if MODE == 'full' and os.environ.get('SKIP') != '1':
    bpy.ops.export_scene.gltf(filepath=GLB, export_format='GLB', export_image_format='JPEG', export_jpeg_quality=92); print('GLB', os.path.getsize(GLB)//1000000, 'MB', round(time.time()-t0), 's', flush=True)
if MODE == 'full': bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; bpy.ops.import_scene.gltf(filepath=GLB)
# ---- daylight: one sun, open sky, stone quay
def quay():
    bpy.ops.mesh.primitive_plane_add(size=40); f = bpy.context.object; m = bpy.data.materials.new('quay'); m.use_nodes = True; n = m.node_tree.nodes; L = m.node_tree.links.new; b = n['Principled BSDF']; b.inputs['Roughness'].default_value = .9; f.data.materials.append(m)
    if clay: b.inputs['Base Color'].default_value = (.36, .35, .34, 1); return
    tc = n.new('ShaderNodeTexCoord'); S = D+'tex/quay_'; mp = n.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (1/2.4,)*3; L(tc.outputs['Object'], mp.inputs[0])
    for s, nc in (('c', 0), ('n', 1)):
        t = n.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(S+s+'.png'); L(mp.outputs[0], t.inputs[0])
        if nc: t.image.colorspace_settings.name = 'Non-Color'; nm = n.new('ShaderNodeNormalMap'); L(t.outputs[0], nm.inputs['Color']); L(nm.outputs[0], b.inputs['Normal'])
        else: L(t.outputs[0], b.inputs['Base Color'])
quay()
l = bpy.data.lights.new('s', 'SUN'); l.energy = 3.6; l.angle = .012; l.color = (1, .94, .85); o = bpy.data.objects.new('s', l); sc.collection.objects.link(o); o.rotation_euler = V((-.62, -.60, .72)).to_track_quat('Z', 'Y').to_euler()
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; t_ = w.node_tree; g = t_.nodes['Background']; g.inputs[1].default_value = .75; tc = t_.nodes.new('ShaderNodeTexCoord'); sx = t_.nodes.new('ShaderNodeSeparateXYZ'); mr = t_.nodes.new('ShaderNodeMapRange'); cr = t_.nodes.new('ShaderNodeValToRGB'); mr.inputs['From Min'].default_value = -1; e = cr.color_ramp.elements; e[0].position = 0; e[0].color = (.25, .22, .18, 1); e[1].position = 1; e[1].color = (.24, .42, .80, 1)
for at, c_ in ((.48, (.35, .32, .27, 1)), (.52, (.80, .87, .97, 1))): e.new(at).color = c_
for p, q in ((tc.outputs['Generated'], sx.inputs[0]), (sx.outputs['Z'], mr.inputs['Value']), (mr.outputs[0], cr.inputs[0]), (cr.outputs[0], g.inputs[0])): t_.links.new(p, q)
r = sc.render; r.engine = 'CYCLES'; sc.cycles.samples = RAYS; sc.cycles.use_denoising = True; sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'; r.threads_mode = 'FIXED'; r.threads = int(os.environ.get('THREADS', 10)); r.use_persistent_data = False
try:
    p = bpy.context.preferences.addons['cycles'].preferences; p.compute_device_type = 'OPTIX'; p.get_devices(); [setattr(d, 'use', d.type == 'OPTIX') for d in p.devices]; sc.cycles.device = 'GPU' if any(d.use for d in p.devices) else 'CPU'; print('DEVICE', sc.cycles.device)
except Exception as x: print('DEVICE processor', x)
cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co; cam.clip_start = .01
P = dict(whole=(8, 16, (-.03, -.06, .40), 2.15, 40), side=(215, 20, (-.03, -.06, .40), 2.15, 40), top=(-15, 42, (0, -.05, .885), .30, 50), rope=(-4, 8, (0, -.185, .555), .30, 50), iron=(18, 10, (.055, -.14, .795), .30, 46), fray=(25, 32, (.38, -.50, .02), .30, 50), coil=(-30, 35, (-.47, -.45, .02), .45, 50), foot=(-20, 12, (-.05, -.14, .16), .32, 50))
RC = np.load(D+'shape.npz')['rope_c']; P['fray'] = (25, 32, tuple(RC[-1]+[.0, -.02, 0]), .32, 50); P['coil'] = (-30, 35, tuple(RC[20]), .32, 50)
P['45'] = (-45, 30, (-.06, -.1, .36), 2.1, 40)
for v in [q for q in VIEWS if q != 'none']:
    az, el, t, dist, fov = P[v]; az, el = math.radians(az), math.radians(el); d = V((math.sin(az)*math.cos(el), -math.cos(az)*math.cos(el), math.sin(el))); co.location = V(t)+d*dist; co.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); cam.angle = math.radians(fov); r.resolution_x = RES; r.resolution_y = RES; r.filepath = D+('c_' if clay else 'r_')+v+'.png'; bpy.ops.render.render(write_still=True); print('PICTURE', v, round(time.time()-t0), 's', flush=True)
