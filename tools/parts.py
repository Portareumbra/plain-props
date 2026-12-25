"""parts.py - small helpers for build.py. Metres, Blender axes, front looks to -Y. All random numbers come from seeds."""
import bpy, bmesh, math, os, sys
from mathutils import Vector, Matrix, noise

def args():
    return sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else sys.argv[1:]

def fresh():
    bpy.ops.wm.read_factory_settings(use_empty=True)

def material(name, colour=(0.5, 0.4, 0.3), rough=0.8, metal=0.0):
    m = bpy.data.materials.get(name)
    if not m:
        m = bpy.data.materials.new(name); m.use_nodes = True
        b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
        b.inputs['Base Color'].default_value = (*colour, 1); b.inputs['Roughness'].default_value = rough; b.inputs['Metallic'].default_value = metal
        m.diffuse_color = (*colour, 1)
    return m

def tint(colour, f):
    """lighter or darker, the hue stays"""
    return tuple(min(1, x*f) for x in colour)

def obj(bm, name, mat):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    me.materials.append(mat); o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    return o

def board(name, size, mat, at=(0, 0, 0), turn=(0, 0, 0), round_edge=0.004, cuts=0, wobble=0.0, seed=0):
    """A box with rounded edges, middle at `at`, `turn` in degrees. cuts + wobble (metres) make it uneven like hewn wood."""
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1)
    bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    if round_edge: bmesh.ops.bevel(bm, geom=bm.edges[:], offset=min(round_edge, min(size)*0.3), segments=2, profile=0.6, affect='EDGES')
    if cuts: 
        long = [e for e in bm.edges if e.calc_length() > max(size)/(cuts+1)]
        bmesh.ops.subdivide_edges(bm, edges=long, cuts=cuts, use_grid_fill=True)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    if wobble: shake(bm, wobble, 6.0, seed)
    o = obj(bm, name, mat); place(o, at, turn); return o

def lathe(name, line, mat, at=(0, 0, 0), turn=(0, 0, 0), steps=48, wobble=0.0, seed=0):
    """Turned round Z. line = [(radius, z), ...] from bottom to top; radius 0 at an end closes it to a point, otherwise it gets a flat cap."""
    bm = bmesh.new(); rings = []
    for r, z in line:
        rings.append([bm.verts.new((0, 0, z))] if r <= 1e-6 else [bm.verts.new((r*math.cos(2*math.pi*k/steps), r*math.sin(2*math.pi*k/steps), z)) for k in range(steps)])
    for a, b in zip(rings, rings[1:]):
        for k in range(steps):
            j = (k+1) % steps
            if len(a) == 1 and len(b) == 1: continue
            if len(a) == 1: bm.faces.new((a[0], b[j], b[k]))
            elif len(b) == 1: bm.faces.new((a[k], a[j], b[0]))
            else: bm.faces.new((a[k], a[j], b[j], b[k]))
    if len(rings[0]) > 1: bm.faces.new(rings[0][::-1])
    if len(rings[-1]) > 1: bm.faces.new(rings[-1])
    if wobble: shake(bm, wobble, 6.0, seed)
    o = obj(bm, name, mat); place(o, at, turn); return o

def tube(name, points, radii, mat, steps=16, flat=1.0, wobble=0.0, seed=0):
    """A round (flat < 1: flattened) body along points; one radius or one for each point. Closed at both ends."""
    P = [Vector(p) for p in points]; R = radii if hasattr(radii, '__len__') else [radii]*len(P)
    bm = bmesh.new(); rings = []; up = None
    for i, p in enumerate(P):
        d = (P[min(i+1, len(P)-1)]-P[max(i-1, 0)]).normalized()
        up = (up - d*up.dot(d)).normalized() if up else d.orthogonal().normalized()
        side = d.cross(up)
        rings.append([bm.verts.new(p + up*R[i]*math.cos(2*math.pi*k/steps) + side*R[i]*flat*math.sin(2*math.pi*k/steps)) for k in range(steps)])
    for a, b in zip(rings, rings[1:]):
        for k in range(steps): bm.faces.new((a[k], a[(k+1) % steps], b[(k+1) % steps], b[k]))
    bm.faces.new(rings[0][::-1]); bm.faces.new(rings[-1])
    if wobble: shake(bm, wobble, 12.0, seed)
    return obj(bm, name, mat)

def shake(bm, much, scale, seed=0):
    """moves the points by smooth noise: uneven, but never torn, because the same place always moves the same way"""
    s = Vector((seed*17.3, seed*5.1, seed*9.7))
    # noise.noise_vector is NOT used: Blender starts it anew at every run, the model would differ each time
    def at(p): return Vector((noise.noise(p), noise.noise(p + Vector((31.7, 11.3, 5.9))), noise.noise(p + Vector((7.1, 43.9, 23.3)))))
    for v in bm.verts: v.co += at(v.co*scale + s)*much

def place(o, at=(0, 0, 0), turn=(0, 0, 0)):
    """moves the points themselves, the origin stays at 0"""
    M = Matrix.Translation(at) @ Matrix.Rotation(math.radians(turn[2]), 4, 'Z') @ Matrix.Rotation(math.radians(turn[1]), 4, 'Y') @ Matrix.Rotation(math.radians(turn[0]), 4, 'X')
    o.data.transform(M); return o

def join(objects, name):
    """several objects become one part; they may overlap, each stays closed in itself"""
    bm = bmesh.new(); mats = []
    for o in objects:
        base = []
        for m in o.data.materials:
            if m not in mats: mats.append(m)
            base.append(mats.index(m))
        n = len(bm.faces); bm.from_mesh(o.data); bm.faces.ensure_lookup_table()
        for f in bm.faces[n:]: f.material_index = base[f.material_index]
    for o in objects: bpy.data.objects.remove(o)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    for m in mats: me.materials.append(m)
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); return o

def uv_metres(o):
    """UV map by the direction of each face, 1 = 1 metre"""
    me = o.data; uv = me.uv_layers.get('UVMap') or me.uv_layers.new(name='UVMap')
    for p in me.polygons:
        a = max(range(3), key=lambda i: abs(p.normal[i])); i, j = [(1, 2), (0, 2), (0, 1)][a]
        for l in p.loop_indices: c = me.vertices[me.loops[l].vertex_index].co; uv.data[l].uv = (c[i], c[j])
