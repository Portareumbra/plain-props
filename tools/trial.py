"""trial.py <piece> <out folder> [step] : a quick look before the long bake. The game mesh goes through the gate, the fine model is drawn from 1 m and from 30 cm.
Needs Blender on the path as `blender`, or BLENDER. `baked` in the place of step: the same for the finished model that lies in the folder. The places of the near pictures stand in fine/trial.txt: piece height c:azimuth,elevation,x,y,z d:... (x y z = share of the box)"""
import sys, os, math, json, subprocess, runpy
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if sys.argv[1].startswith('bread_'): sys.exit(subprocess.call(['bash', 'setup/run.sh', 'fine/loaf.py', sys.argv[1], sys.argv[2]], cwd=R))
if sys.argv[1].startswith('knead_'): sys.exit(subprocess.call(['bash', 'setup/run.sh', 'fine/trough.py', sys.argv[1], sys.argv[2]], cwd=R)) # a piece with its own maker
if sys.argv[1].startswith('house_'): sys.exit(subprocess.call(['bash', 'setup/run.sh', 'fine/house.py', sys.argv[1], sys.argv[2]], cwd=R)) # a piece with its own maker
def line(piece):
    L = [l.split() for l in open(os.path.join(R, 'fine', 'trial.txt'))]; return next((l for l in L if l[:1] == [piece]), None) or next(l for l in L if l[:1] == [piece.partition('_')[0]])
def inside(what, piece, out):
    import bpy
    from mathutils import Vector as V
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
    if what == 'low':
        sys.path.insert(0, os.path.join(R, 'tools')); import fine; O, k = fine.low(fine.load(piece)['parts'](), 2048); m = bpy.data.materials.new('M_'+piece); [o.select_set(True) for o in O]
        bpy.context.view_layer.objects.active = O[0]; bpy.ops.object.join(); o = bpy.context.object; o.name = o.data.name = piece; o.data.materials.clear(); o.data.materials.append(m); bpy.ops.export_scene.gltf(filepath=f'{out}/{piece}.glb', export_format='GLB'); print('DENS', piece, round(k), 'pixels a metre at 2048', [round(x, 3) for x in o.dimensions]); return
    if what == 'baked': bpy.ops.import_scene.gltf(filepath=f'{out}/{piece}.glb'); M = [o for o in sc.objects if o.type == 'MESH']
    else:
        with bpy.data.libraries.load(f'{out}/{piece}.blend') as (x, y): y.objects = x.objects
        M = [o for o in y.objects if o.type == 'MESH']; [sc.collection.objects.link(o) for o in y.objects]
    bpy.context.view_layer.update(); P = [o.matrix_world @ V(c) for o in M for c in o.bound_box]; lo = V([min(p[i] for p in P) for i in range(3)]); hi = V([max(p[i] for p in P) for i in range(3)])
    bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, lo.z)); f = bpy.context.object; m = bpy.data.materials.new('f'); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (.42, .40, .37, 1); b.inputs['Roughness'].default_value = .95; f.data.materials.append(m)
    l = bpy.data.lights.new('s', 'SUN'); l.energy = 3.2; l.angle = .03; l.color = (1, .94, .84); o = bpy.data.objects.new('s', l); o.rotation_euler = (math.radians(50), 0, -.75); sc.collection.objects.link(o)
    w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; g = w.node_tree.nodes['Background']; g.inputs[1].default_value = .7
    t_ = w.node_tree; tc = t_.nodes.new('ShaderNodeTexCoord'); sx = t_.nodes.new('ShaderNodeSeparateXYZ'); mr = t_.nodes.new('ShaderNodeMapRange'); cr = t_.nodes.new('ShaderNodeValToRGB'); mr.inputs['From Min'].default_value = -1      # sky above, ground below: a flat one-colour sky hides a wrong metal map
    e = cr.color_ramp.elements; e[0].position = 0; e[0].color = (.10, .07, .04, 1); e[1].position = 1; e[1].color = (.22, .42, .85, 1)
    for at, c_ in ((.48, (.30, .23, .15, 1)), (.52, (.85, .90, 1, 1))): e.new(at).color = c_
    for a_, b_ in ((tc.outputs['Generated'], sx.inputs[0]), (sx.outputs['Z'], mr.inputs['Value']), (mr.outputs[0], cr.inputs[0]), (cr.outputs[0], g.inputs[0])): t_.links.new(a_, b_)
    r = sc.render; r.engine = 'CYCLES'; sc.cycles.samples = int(os.environ.get('PROPS_RAYS', 24)); sc.cycles.use_denoising = True; sc.view_settings.view_transform = 'AgX'; r.resolution_x = r.resolution_y = int(os.environ.get('PROPS_VIEW', 800)); r.image_settings.file_format = 'JPEG'; r.image_settings.quality = 93
    cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co; cam.clip_start = .01; cam.angle = math.radians(46); D = bpy.context.evaluated_depsgraph_get(); views = {'m': (32, 24, .5, .5, .45)}; views.update({q[0]: tuple(map(float, q[2:].split(','))) for q in line(piece)[2:]})
    for v, (az, el, *q) in views.items():
        a, e = math.radians(az), math.radians(el); d = V((math.sin(a)*math.cos(e), -math.cos(a)*math.cos(e), math.sin(e))); t = V([lo[i]+(hi[i]-lo[i])*q[i] for i in range(3)])
        if v != 'm': ok, p, *_ = sc.ray_cast(D, t+d*1.5, -d); t = p if ok and p.z > .01 else t
        co.location = t+d*(1+(hi-lo).length*.25 if v == 'm' else .30); co.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler(); r.filepath = f'{out}/{piece}_{"b" if what == "baked" else "n"}_{v}.jpg'; bpy.ops.render.render(write_still=True)
if '--inside' in sys.argv: inside(*sys.argv[sys.argv.index('--inside')+1:][:3]); sys.exit(0)
if __name__ == '__main__':
    piece, out = sys.argv[1], os.path.abspath(sys.argv[2]); step = sys.argv[3] if len(sys.argv) > 3 else '.0014'; os.makedirs(out, exist_ok=True); h = float(line(piece)[1])*math.prod(dict(tall=1.22, low=.80, small=.76).get(w, 1) for w in piece.split('_')); T = f'{out}/{piece}_task.json'; me = os.path.abspath(__file__); say = []
    json.dump(dict(name=piece, parts=[dict(name=piece, origin_check=dict(foot=True))], size=[None, None, h or None], triangles=[2000, 40000], tolerance=.06), open(T, 'w'))
    gate = [R+'/tools/gate.py', '--', T, f'{out}/{piece}.glb', '--samples', '16']
    for c in (gate, [me, '--', '--inside', 'baked', piece, out]) if step == 'baked' else ([me, '--', '--inside', 'low', piece, out], gate, [R+'/tools/fine.py', '--', 'high', piece, '--out', out, '--step', step], [me, '--', '--inside', 'see', piece, out]):
        r = subprocess.run([os.environ.get('BLENDER', 'blender'), '-b', '--factory-startup', '--python-exit-code', '1', '-P', *c], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
        for l in r.stdout.splitlines():
            if l.startswith(('DENS', 'GATE', 'HIGH', 'SAVED')) or 'Error' in l or 'float' in l: say.append(l[:300]); print(say[-1], flush=True)
    for e in ('.blend', '_task.json'): os.path.exists(out+'/'+piece+e) and os.remove(out+'/'+piece+e)
    open(f'{out}/{piece}.txt', 'w').write('\n'.join(say)+'\n')
