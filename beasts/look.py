# python look.py MODEL.glb OUT : the standing figure from the front, three quarters, side and back, and its head from the front. Cycles on the processor.
import bpy, sys, math, mathutils
glb, OUT = sys.argv[-2], sys.argv[-1]; V = mathutils.Vector
bpy.ops.wm.read_factory_settings(use_empty=True); S = bpy.context.scene; bpy.ops.import_scene.gltf(filepath=glb)
arm = [o for o in S.objects if o.type == 'ARMATURE'][0]; ms = [o for o in S.objects if o.type == 'MESH' and o.visible_get() and not o.name.startswith('Icosphere')]
acts = {a.name.split('|')[-1]: a for a in bpy.data.actions}
k = next((k for k in acts if k.split('.')[0].split('_beast')[0] == 'Stand'), next(iter(acts))); a = acts[k]
ad = arm.animation_data or arm.animation_data_create()
for t in ad.nla_tracks: t.mute = True
ad.action = a
if getattr(ad, 'action_suitable_slots', None): ad.action_slot = ad.action_suitable_slots[0]
S.frame_set(int(a.frame_range[0])+2)
def box():
    dg = bpy.context.evaluated_depsgraph_get(); lo = V((9e9,)*3); hi = -lo
    for m in ms:
        e = m.evaluated_get(dg); me = e.to_mesh()
        for v in me.vertices:
            p = e.matrix_world @ v.co
            for i in range(3): lo[i] = min(lo[i], p[i]); hi[i] = max(hi[i], p[i])
        e.to_mesh_clear()
    return lo, hi
R = bpy.data.objects.new('root', None); S.collection.objects.link(R)
for o in S.objects:
    if o.parent is None and o is not R: o.parent = R
bpy.context.view_layer.update(); lo, hi = box(); s = 2.7/(hi.z-lo.z); R.scale = (s,)*3; bpy.context.view_layer.update(); lo, hi = box(); R.location = (-(lo.x+hi.x)/2, -(lo.y+hi.y)/2, -lo.z)
S.render.engine = 'CYCLES'; S.cycles.samples = 24; S.cycles.use_denoising = True; S.view_settings.view_transform = 'AgX'
S.render.image_settings.file_format = 'JPEG'; S.render.image_settings.quality = 90
W = bpy.data.worlds.new('w'); S.world = W; W.use_nodes = True; bg = W.node_tree.nodes['Background']; bg.inputs[0].default_value = (.55, .56, .58, 1); bg.inputs[1].default_value = .7
C = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); S.collection.objects.link(C); S.camera = C; C.data.sensor_fit = 'VERTICAL'
L = []
for en, rot in ((3.2, (50, 0, 35)), (1.0, (65, 0, -60))):
    l = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN')); l.data.energy = en; l.data.angle = .1; S.collection.objects.link(l); L.append((l, rot))
def shot(f, ang, dist, z, tz, fov, w, h):
    a = math.radians(ang); C.location = (math.sin(a)*dist, -math.cos(a)*dist, z); C.rotation_euler = (V((0, 0, tz))-C.location).to_track_quat('-Z', 'Y').to_euler(); C.data.angle = math.radians(fov)
    for l, r in L: l.rotation_euler = [math.radians(r[0]), 0, math.radians(r[2])+a]
    S.render.resolution_x, S.render.resolution_y = w, h; S.render.filepath = f'{OUT}/{f}.jpg'; bpy.ops.render.render(write_still=True)
for v, a in (('front', 0), ('q', 40), ('side', 90), ('back', 180)): shot('view_'+v, a, 5.2, 1.6, 1.35, 35, 600, 900)
shot('view_head', 0, 2.3, 2.15, 2.1, 40, 700, 600)
h = arm.pose.bones.get('hand_l')
if h:
    p = arm.matrix_world @ ((h.head+h.tail)/2)
    for f, ang in (('view_hand', 25),):
        a2 = math.radians(ang); C.location = p + V((math.sin(a2), -math.cos(a2), .25))*1.3; C.rotation_euler = (p-C.location).to_track_quat('-Z', 'Y').to_euler(); C.data.angle = math.radians(38)
        S.render.resolution_x, S.render.resolution_y = 500, 500; S.render.filepath = f'{OUT}/{f}.jpg'; bpy.ops.render.render(write_still=True)
# as it was carved, arms out: what the body is before the arms come down
arm.data.pose_position = 'REST'; bpy.context.view_layer.update()
for v, a in (('front', 0), ('q', 40), ('back', 180)): shot('rest_'+v, a, 5.6, 1.6, 1.35, 40, 900, 900)
