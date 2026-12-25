"""more.py - helpers for families: turned vessels with a real wall, closed ring ropes, planks with bare edges, piles of goods. Metres, seeds only."""
import bpy, bmesh, math
from mathutils import Vector, Matrix, noise
import parts as p

def n1(x, s): return noise.noise(Vector((x, s*7.13+.31, s*3.7+.17)))
def n3(v, s, f=1.0): return noise.noise(v*f+Vector((s*13.7, s*4.9, s*8.3)))

def smooth(points, n):
    """a soft line (Catmull-Rom) through (r, z) points, n steps for each piece"""
    P = [Vector((a, b, 0)) for a, b in points]; out = []
    for i in range(len(P)-1):
        a, b, c, d = P[max(i-1, 0)], P[i], P[i+1], P[min(i+2, len(P)-1)]
        for k in range(n): t = k/n; q = .5*((2*b)+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3); out.append((max(q.x, .0005), q.y))
    return out+[tuple(P[-1][:2])]

def pot(name, line, wall, clay, bands=(), steps=80, ridge=.0008, oval=.012, lean=0.0, seed=0, chips=0, floor=.02):
    """A thrown pot: line = [(r, z)] outside from the foot to the lip. The inside follows at `wall`, so it is one closed skin.
    bands = [(z0, z1, material)] painted outside; ridge = height of the potter's finger grooves; chips = broken places at the lip."""
    out = line; H = out[-1][1]; z0 = out[0][1]
    inn = [(max(r-wall, .001), z) for r, z in out if z > z0+floor]; lip = [(out[-1][0]-wall*.25, H+wall*.35), (out[-1][0]-wall*.75, H+wall*.35)]
    rows = out+lip+inn[::-1]; no = len(out); bm = bmesh.new(); rings = []; mats = [clay]
    hit = [(2*math.pi*(.5+.5*n1(i*3.3+1, seed+50)), .05+.10*abs(n1(i*1.7, seed+51)), wall*(.5+1.1*abs(n1(i*2.9, seed+52)))) for i in range(chips)]
    for i, (r, z) in enumerate(rows):
        g = ridge*math.sin(z*430+5*n1(z*9, seed)) if 2 < i < no-3 else 0; ring = []
        for k in range(steps):
            a = 2*math.pi*k/steps; q = r+g+r*oval*math.cos(2*a+seed)+.0016*noise.noise(Vector((math.cos(a)*2, math.sin(a)*2, z*7+seed*3.1)))
            zz = z
            if i >= no-2 and i <= no+3:
                for c, w, d in hit: e = (a-c+math.pi) % (2*math.pi)-math.pi; zz -= d*max(0, 1-(e/w)**2)
            ring.append(bm.verts.new((q*math.cos(a)+lean*(z-z0)**2, q*math.sin(a), zz)))
        rings.append(ring)
    top = bm.faces.new(rings[0][::-1]); bot = bm.faces.new(rings[-1])
    for i, (a, b) in enumerate(zip(rings, rings[1:])):
        zm = (rows[i][1]+rows[i+1][1])/2; m = 0
        if i < no-1:
            for u, v, mat in bands:
                if u <= zm < v:
                    if mat not in mats: mats.append(mat)
                    m = mats.index(mat)
        for k in range(steps): f = bm.faces.new((a[k], a[(k+1) % steps], b[(k+1) % steps], b[k])); f.material_index = m
    bmesh.ops.triangulate(bm, faces=[top, bot]); o = p.obj(bm, name, clay)
    for m in mats[1:]: o.data.materials.append(m)
    return o

def handle(name, a, b, out, mat, r=.011, flat=.55, steps=14, n=18, seed=0, up=0.0):
    """a handle from a to b that swings `out` away from the axis; both ends taper and sit inside the wall"""
    a, b = Vector(a), Vector(b); d = Vector(((a.x+b.x)/2, (a.y+b.y)/2, 0)); d = d.normalized() if d.length > 1e-6 else Vector((1, 0, 0)); P = []; R = []
    for k in range(n+1):
        t = k/n; s = math.sin(math.pi*t)**.62; P.append(a.lerp(b, t)+d*out*s+Vector((0, 0, up*s))+Vector((0, 0, .002*n1(t*3, seed)))); R.append(r*(1+.45*(1-s))*(.45 if k in (0, n) else 1))
    return p.tube(name, P, R, mat, steps=steps, flat=flat, wobble=.0006, seed=seed)

def ring(name, points, r, mat, sides=6, flat=1.0):
    """a rope or withe that closes in itself (no ends)"""
    P = [Vector(q) for q in points]; N = len(P); bm = bmesh.new(); R = []; up = Vector((0, 0, 1))
    for i, q in enumerate(P):
        d = (P[(i+1) % N]-P[i-1]).normalized(); side = d.cross(up).normalized(); u = side.cross(d)
        R.append([bm.verts.new(q+side*r*flat*math.cos(2*math.pi*k/sides)+u*r*math.sin(2*math.pi*k/sides)) for k in range(sides)])
    for i in range(N):
        a, b = R[i], R[(i+1) % N]
        for k in range(sides): bm.faces.new((a[k], a[(k+1) % sides], b[(k+1) % sides], b[k]))
    return p.obj(bm, name, mat)

def plank(name, size, skin, bare, at, seed, cuts=(1, 1, 24), rough=.0012, worn=.35, split=0):
    """A sawn and adzed board, long side Z. Flat faces carry `skin` (paint), the rounded edges and the ends `bare` wood; finer wear belongs into the material. split = depth of a drying crack from one end."""
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1); bmesh.ops.scale(bm, vec=size, verts=bm.verts)
    for ax, c in enumerate(cuts):
        for k in range(1, c+1):
            q = [0, 0, 0]; q[ax] = -size[ax]/2+size[ax]*k/(c+1); no = [0, 0, 0]; no[ax] = 1
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:]+bm.edges[:]+bm.faces[:], plane_co=q, plane_no=no)
    sharp = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > .5]; e0 = min(.004, min(size)*.22)
    before = set(bm.faces); r = bmesh.ops.bevel(bm, geom=sharp, offset=e0, segments=2, profile=.6, affect='EDGES'); new = set(r['faces'])
    for f in bm.faces:
        c = f.calc_center_median(); f.material_index = 1 if skin != bare and (f in new or abs(c.z) > size[2]/2-.012*worn/.3) else 0
    for v in bm.verts:
        c = v.co.copy(); k = Vector((c.x*3, c.y*3, c.z*2.2)); v.co += Vector((n3(k, seed, 1.0)*rough*2.2, n3(Vector((c.x*30, c.y, c.z*4)), seed+1)*rough, 0))
        if abs(c.z) > size[2]/2-.02: v.co.z += n3(c, seed+2, 25)*rough*2.5
        if split and c.z < -size[2]/2+split and abs(c.x) < size[0]*.2: v.co.y *= 1-.35*(1-(c.z+size[2]/2)/split)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    o = p.obj(bm, name, skin)
    if skin != bare: o.data.materials.append(bare)
    return p.place(o, at)

def nail(at, r, mat, seed, face=-1):
    """a hand-made nail head with a small dome, looks to -Y (face=-1) or +Y"""
    k = 1+.18*n1(seed*1.3, 4); o = p.lathe('nail', [(r*.5*k, -.006), (r*.95*k, 0), (r*k, .0012), (r*.72*k, .0036), (0, .0046)], mat, steps=10, wobble=.0004, seed=seed)
    return p.place(o, at, (90 if face < 0 else -90, 0, 0))

def pile(R, z, dome, rad, count, make, base, below=None):
    """things lying as a heap: `base` is a closed dome that fills the vessel, the things sink a third into it. below = radius of the vessel 3 cm deeper, so that nothing comes out of a slanting wall. make(i, place, turn) -> object"""
    B = []; row = []; rr = R*.93
    line = [(min(R, below or R*.97), z-.03), (R if not below else min(R, R+(below-R)*.2), z-.006), (rr, z)]+[(rr*math.cos(t*math.pi/16), z+dome*math.sin(t*math.pi/16)) for t in range(1, 8)]+[(0, z+dome)]
    B.append(p.lathe('fill', line, base, steps=36, wobble=.002, seed=9))
    tries = 0; g = 2.399963
    for i in range(count):
        t = math.sqrt((i+.5)/count); a = i*g+.25*n1(i*1.7, 5); d = min(rr*t, max(rr-rad*.75, rr*.5)*(.98+.04*n1(i, 6))) if t > .5 else rr*t; h = dome*math.sqrt(max(0, 1-(d/rr)**2))
        B.append(make(i, (d*math.cos(a), d*math.sin(a), z+h+rad*.30), (math.degrees(3*n1(i*2.1, 7)), math.degrees(3*n1(i*1.3, 8)), math.degrees(6*n1(i*.9, 9)))))
    return B

def even(o, size):
    """the skin made anew from small even squares: overlapping or pointed bodies become one closed body"""
    d = o.modifiers.new('r', 'REMESH'); d.mode = 'VOXEL'; d.voxel_size = size; bpy.context.view_layer.update()
    me = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get())); o.modifiers.clear(); o.data = me; return o

def rock(size, mat, R, seed, cuts=16, voxel=None, rough=1.0):
    """a stone: a ball cut flat by random planes, then weathered. size = (x, y, z), middle at 0"""
    bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=3, radius=.62)
    for _ in range(cuts):
        n = Vector((R.gauss(0, 1), R.gauss(0, 1), R.gauss(0, 1))).normalized(); q = bmesh.ops.bisect_plane(bm, geom=bm.verts[:]+bm.edges[:]+bm.faces[:], plane_co=n*R.uniform(.40, .52), plane_no=n, clear_outer=True)
        e = [x for x in q['geom_cut'] if isinstance(x, bmesh.types.BMEdge)]
        if e: bmesh.ops.contextual_create(bm, geom=e)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4]); lo = [min(v.co[i] for v in bm.verts) for i in range(3)]; hi = [max(v.co[i] for v in bm.verts) for i in range(3)]
    for v in bm.verts: v.co = Vector([(v.co[i]-(lo[i]+hi[i])/2)/(hi[i]-lo[i])*size[i] for i in range(3)])
    return weather(even(p.obj(bm, 'stone', mat), voxel or max(size)/38), seed, max(size), rough)

def weather(o, seed, big, rough=1.0):
    """broad dents, small knocks and grain on a finely divided stone"""
    N = [v.normal.copy() for v in o.data.vertices]
    for v, n in zip(o.data.vertices, N):
        c = v.co/big; v.co += n*big*rough*(.030*n3(c, seed, 2.6)+.014*n3(c, seed+1, 7)-.012*max(0, abs(n3(c, seed+2, 4))-.28)*3+.004*n3(c, seed+3, 24))
    return o

def mossy(r, h, mat, R, seed, blades=260):
    """a cushion of moss: uneven outline, small humps, fine blades. Foot at z 0"""
    o = p.lathe('moss', [(r*k, h*(1-k**2.4)**.8) for k in (1, .985, .95, .9, .82, .74, .66, .58, .5, .42, .34, .26, .18, .1)]+[(0, h)], mat, steps=64)
    def top(x, y): a = math.atan2(y, x); q = math.hypot(x, y); w = 1+.16*n1(a*1.1+4, seed)+.07*math.sin(5*a+seed); k = min(1, q/(r*w)); return w, h*(1-k**2.4)**.8*(1+.55*n3(Vector((x, y, 0)), seed, 28)+.25*n3(Vector((x, y, 0)), seed+1, 70))
    for v in o.data.vertices:
        w = top(v.co.x, v.co.y)[0]; f = v.co.z > 1e-6; v.co.x *= w; v.co.y *= w
        if f: v.co.z = max(.0004, top(v.co.x, v.co.y)[1])
    B = [o]
    for i in range(blades):
        t = R.uniform(0, 6.283); q = r*math.sqrt(R.random())*.93; x, y = q*math.cos(t), q*math.sin(t); z = top(x, y)[1]; l = R.uniform(.006, .015); b = R.uniform(.0014, .0026); d = R.uniform(0, 6.283); k = R.uniform(.1, .7)*l
        B.append(p.tube('blade', [(x, y, max(.0005, z-.012)), (x+k*.3*math.cos(d), y+k*.3*math.sin(d), z+l*.55), (x+k*math.cos(d), y+k*math.sin(d), z+l)], [b, b*.8, b*.2], mat, steps=3))
    return p.join(B, 'moss')
