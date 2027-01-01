"""blender -b -P scene.py -- <folder> <scans> build|shot <views> : mesh.npz + tex -> pictures r_*.png; build also writes piece.glb when GLB=1."""
import bpy, sys, math, os, time, numpy as np
from mathutils import Vector as V, Matrix, noise as mn
a = sys.argv[sys.argv.index('--')+1:]; D, SC, MODE, VIEWS = a[0].rstrip('/')+'/', a[1].rstrip('/')+'/', a[2], a[3].split(',')
RAYS = int(os.environ.get('RAYS', 48)); RES = int(os.environ.get('RES', 1000)); t0 = time.time()
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; GLB = D+'piece.glb'
def mat(name, tex, color=(.5, .5, .5), rough=.7):
    m = bpy.data.materials.new(name); m.use_nodes = True; n = m.node_tree.nodes; L = m.node_tree.links.new; p = n['Principled BSDF']; p.inputs['Specular IOR Level'].default_value = .35
    if tex is None: p.inputs['Base Color'].default_value = (*color, 1); p.inputs['Roughness'].default_value = rough; return m
    def img(s, nc):
        t = n.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(D+f'tex/{tex}_{s}.png'); t.extension = 'EXTEND' if tex == 'hand' else 'REPEAT'
        if nc: t.image.colorspace_settings.name = 'Non-Color'
        return t
    L(img('c', 0).outputs[0], p.inputs['Base Color']); nm = n.new('ShaderNodeNormalMap'); L(img('n', 1).outputs[0], nm.inputs['Color']); L(nm.outputs[0], p.inputs['Normal']); L(img('r', 1).outputs[0], p.inputs['Roughness']); return m
def mesh(name, v, f, uv, m):
    me = bpy.data.meshes.new(name); me.vertices.add(len(v)); me.vertices.foreach_set('co', v.astype(np.float32).ravel()); k = f.shape[1]; me.loops.add(f.size); me.polygons.add(len(f)); me.loops.foreach_set('vertex_index', f.astype(np.int32).ravel()); me.polygons.foreach_set('loop_start', np.arange(0, f.size, k, dtype=np.int32)); me.update(calc_edges=True)
    u = me.uv_layers.new(name='UVMap'); u.data.foreach_set('uv', uv.astype(np.float32).ravel()); me.materials.append(m); me.polygons.foreach_set('use_smooth', np.full(len(f), True)); me.update(); o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); print('MESH', name, len(f)*2, 'triangles', flush=True); return o
Q = np.load(D+'mesh.npz'); Z0, H, CAM, HAND = Q['z0']
def build():
    O = [mesh('wall', Q['wall_v'], Q['wall_f'], Q['wall_uv'], mat('M_Clay', 'wall')), mesh('handles', Q['hand_v'], Q['hand_f'], Q['hand_uv'], mat('M_ClayHandle', 'hand'))]
    if 'stop_v' in Q: O.append(mesh('stopper', Q['stop_v'], Q['stop_f'], Q['stop_uv'], mat('M_Pitch', None, (.007, .0055, .004), .30)))
    bpy.ops.object.select_all(action='DESELECT')
    for o in O: o.select_set(True)
    bpy.context.view_layer.objects.active = O[0]; bpy.ops.object.join(); bpy.context.object.name = bpy.context.object.data.name = 'amphora'
if MODE == 'build':
    build()
    if os.environ.get('GLB') == '1': bpy.ops.export_scene.gltf(filepath=GLB, export_format='GLB', export_image_format='JPEG', export_jpeg_quality=94); print('GLB', os.path.getsize(GLB)//1000000, 'MB', flush=True)
if os.environ.get('GLB') == '1': bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; bpy.ops.import_scene.gltf(filepath=GLB)
# ---- ground: sand and stone, the jar leaning in a plain wooden rack, the foot free
def ground_mat():
    m = bpy.data.materials.new('ground'); m.use_nodes = True; n = m.node_tree.nodes; L = m.node_tree.links.new; p = n['Principled BSDF']; p.inputs['Roughness'].default_value = .95
    tc = n.new('ShaderNodeTexCoord'); mp = n.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (1/1.1,)*3; L(tc.outputs['Object'], mp.inputs[0])
    t = n.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(SC+'rock_boulder_dry/diff.jpg'); L(mp.outputs[0], t.inputs[0]); h = n.new('ShaderNodeHueSaturation'); h.inputs['Saturation'].default_value = .6; h.inputs['Value'].default_value = .75; L(t.outputs[0], h.inputs['Color']); x = n.new('ShaderNodeMix'); x.data_type = 'RGBA'; x.blend_type = 'MULTIPLY'; x.inputs[0].default_value = 1; x.inputs[7].default_value = (.95, .74, .50, 1); L(h.outputs[0], x.inputs[6]); L(x.outputs[2], p.inputs['Base Color'])
    d = n.new('ShaderNodeTexImage'); d.image = bpy.data.images.load(SC+'rock_boulder_dry/disp.png'); d.image.colorspace_settings.name = 'Non-Color'; L(mp.outputs[0], d.inputs[0]); b = n.new('ShaderNodeBump'); b.inputs['Distance'].default_value = .02; L(d.outputs[0], b.inputs['Height']); L(b.outputs[0], p.inputs['Normal']); return m
GM = ground_mat(); bpy.ops.mesh.primitive_plane_add(size=30); bpy.context.object.data.materials.append(GM)
def wood_mat():
    m = bpy.data.materials.new('wood'); m.use_nodes = True; n = m.node_tree.nodes; L = m.node_tree.links.new; p = n['Principled BSDF']; p.inputs['Roughness'].default_value = .8
    tc = n.new('ShaderNodeTexCoord'); mp = n.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (3, 60, 60); L(tc.outputs['Object'], mp.inputs[0])
    t = n.new('ShaderNodeTexNoise'); t.inputs['Scale'].default_value = 1; t.inputs['Detail'].default_value = 8; L(mp.outputs[0], t.inputs['Vector'])
    cr = n.new('ShaderNodeValToRGB'); e = cr.color_ramp.elements; e[0].position = .38; e[0].color = (.045, .024, .012, 1); e[1].position = .66; e[1].color = (.23, .14, .07, 1); L(t.outputs['Fac'], cr.inputs[0]); L(cr.outputs[0], p.inputs['Base Color'])
    b = n.new('ShaderNodeBump'); b.inputs['Distance'].default_value = .004; L(t.outputs['Fac'], b.inputs['Height']); L(b.outputs[0], p.inputs['Normal']); return m
WM = wood_mat(); ZR = .265*H
def beam(a, b, w):
    "a roughly squared length of wood from a to b"
    a, b = V(a), V(b); d = b-a; l = d.length; bpy.ops.mesh.primitive_cube_add(size=1); o = bpy.context.object
    for v in o.data.vertices: v.co.x *= l; v.co.y *= w*(1+.12*mn.noise((v.co.x*7, a.x*9, a.z*9))); v.co.z *= w
    o.location = (a+b)/2; o.rotation_euler = d.to_track_quat('X', 'Z').to_euler(); o.data.materials.append(WM)
    o.modifiers.new('b', 'BEVEL').width = .003
wv = Q['wall_v']; ring = wv[np.abs(wv[:, 2]-ZR) < .012]; rr = float(np.hypot(ring[:, 0], ring[:, 1]).max())
right = V((math.cos(CAM+math.pi/2), math.sin(CAM+math.pi/2), 0)); away = V((-math.cos(CAM), -math.sin(CAM), 0))
LIFT = .012; TILT = Matrix.Translation((0, 0, LIFT)) @ Matrix.Rotation(math.radians(8), 4, V((0, 0, 1)).cross(away))
for o in sc.collection.objects:
    if o.type == 'MESH' and o.name.startswith(('amphora', 'wall', 'handles', 'stopper')): bpy.context.view_layer.update(); o.matrix_world = TILT @ o.matrix_world
mid = TILT @ V((0, 0, ZR)); zt = mid.z; mid.z = 0; w = .024; half = rr+w*.5+.001
for s_ in (-1, 1):
    beam(mid+away*half*s_-right*(half+.05)+V((0, 0, zt)), mid+away*half*s_+right*(half+.05)+V((0, 0, zt)), w)
    beam(mid+right*half*s_-away*(half+.012)+V((0, 0, zt-w)), mid+right*half*s_+away*(half+.012)+V((0, 0, zt-w)), w)
    for t_ in (-1, 1):
        top = mid+right*(half+.018)*s_+away*half*t_; beam(top+right*.03*s_+away*.03*t_, top+V((0, 0, zt+.022)), w*1.15)
l = bpy.data.lights.new('s', 'SUN'); l.energy = 5.0; l.angle = .02; l.color = (1, .93, .83); o = bpy.data.objects.new('s', l); sc.collection.objects.link(o); o.rotation_euler = V((-.35, -.72, .60)).to_track_quat('Z', 'Y').to_euler()
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; t_ = w.node_tree; g = t_.nodes['Background']; g.inputs[1].default_value = .85; tc = t_.nodes.new('ShaderNodeTexCoord'); sx = t_.nodes.new('ShaderNodeSeparateXYZ'); mr = t_.nodes.new('ShaderNodeMapRange'); cr = t_.nodes.new('ShaderNodeValToRGB'); mr.inputs['From Min'].default_value = -1; e = cr.color_ramp.elements; e[0].position = 0; e[0].color = (.25, .22, .18, 1); e[1].position = 1; e[1].color = (.24, .42, .80, 1)
for at, c_ in ((.48, (.35, .32, .27, 1)), (.52, (.80, .87, .97, 1))): e.new(at).color = c_
for p, q in ((tc.outputs['Generated'], sx.inputs[0]), (sx.outputs['Z'], mr.inputs['Value']), (mr.outputs[0], cr.inputs[0]), (cr.outputs[0], g.inputs[0])): t_.links.new(p, q)
r = sc.render; r.engine = 'CYCLES'; sc.cycles.samples = RAYS; sc.cycles.use_denoising = True; sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'; r.threads_mode = 'FIXED'; r.threads = int(os.environ.get('THREADS', 4))
try:
    if os.environ.get('CPU') == '1': raise RuntimeError('asked for')
    p = bpy.context.preferences.addons['cycles'].preferences; p.compute_device_type = 'OPTIX'; p.get_devices(); [setattr(d, 'use', d.type == 'OPTIX') for d in p.devices]; sc.cycles.device = 'GPU' if any(d.use for d in p.devices) else 'CPU'
except Exception as x: print('DEVICE processor', x)
cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co; cam.clip_start = .01; cam.sensor_fit = 'VERTICAL'
A = math.degrees(CAM+math.pi/2); HD = math.degrees(HAND+math.pi/2)
# view: azimuth, elevation, target, distance, angle of height
P = {'whole': (A, 17, (0, 0, H*.50), 1.5, 27), 'near': (A+6, 16, (.05*math.cos(CAM)+.035, .05*math.sin(CAM), H-.105), .35, 44),
     'turned': (A+105, 17, (0, 0, H*.50), 1.5, 27), 'back': (A+180, 17, (0, 0, H*.50), 1.5, 27), 'mouth': (A, 55, (0, 0, H-.02), .38, 36), 'handle': (HD-12, 14, (.11*math.cos(HAND), .11*math.sin(HAND), H*.80), .40, 40),
     'stamp': (HD-35, 52, (.125*math.cos(HAND), .125*math.sin(HAND), H*.88), .27, 34), 'foot': (A-20, 18, (0, 0, .08), .45, 40), 'belly': (A-55, 8, (.10*math.cos(CAM-.9), .10*math.sin(CAM-.9), H*.38), .36, 44)}
for v in VIEWS:
    az, el, t, dist, fov = P[v]; az, el = math.radians(az), math.radians(el); d = V((math.sin(az)*math.cos(el), -math.cos(az)*math.cos(el), math.sin(el))); t = TILT @ V(t); co.location = t+d*dist; co.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); cam.angle = math.radians(fov); r.resolution_x = RES*3//4; r.resolution_y = RES; r.filepath = D+'r_'+v+'.png'; bpy.ops.render.render(write_still=True); print('PICTURE', v, round(time.time()-t0), 's', flush=True)
