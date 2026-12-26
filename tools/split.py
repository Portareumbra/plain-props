"""split.py - speed trials of the fine bakes: where the time goes, and one piece shared among processes and machines. fine.py stays as it is.
python tools/split.py today <piece> <map,map> --out DIR          fine.py itself, unchanged, watched once a second
python tools/split.py bake <piece> <map,map|all> --out DIR       the same maps by jobs (one map of one part each)
    --share i/N machines   --procs K bake processes   --build K processes for the high model   --cull hide parts a ray cannot reach
    --samples colour=16,occlusion=80   --seed s   --px n   --step m   --fixed (no step limit)   --persist   --tile n   --limit n (only first n jobs)
python tools/split.py merge <piece> --out DIR <dirs...>          the parts into whole maps
python tools/split.py diff <dir a> <dir b> <piece> --out FILE    how far two sets of maps are apart"""
import sys, os, json, time, math, subprocess, threading, pickle, glob
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(R, 'tools'))
MAPS = ['colour', 'roughness', 'normal', 'occlusion']
ME = os.path.abspath(__file__)

# ---- watching: one line a second from /proc in a process of its own
def sample(path):
    def cpu():
        return {l.split()[0]: [int(v) for v in l.split()[1:9]] for l in open('/proc/stat') if l.startswith('cpu')}
    a = cpu()
    with open(path, 'w') as f:
        while True:
            time.sleep(1); b = cpu(); busy = []
            for k in b:
                if k == 'cpu': continue
                d = [y-x for x, y in zip(a[k], b[k])]; busy.append(1-(d[3]+d[4])/max(1, sum(d)))
            a = b; m = dict(l.split(':') for l in open('/proc/meminfo')); used = (int(m['MemTotal'].split()[0])-int(m['MemAvailable'].split()[0]))/1048576
            f.write(f'{time.time():.1f} {sum(busy):.2f} {used:.2f}\n'); f.flush()

class Watch:
    def __init__(s, out, tag):
        s.path = f'{out}/{tag}_cpu.txt'; s.marks = []; s.out = out; s.tag = tag; s.t0 = time.time()
        s.p = subprocess.Popen([sys.executable, ME, 'sample', s.path]); s.mark('start')
    def mark(s, name): s.marks.append((time.time(), name))
    def done(s, extra):
        s.mark('end'); time.sleep(1.2); s.p.terminate()
        S = [tuple(map(float, l.split())) for l in open(s.path) if len(l.split()) == 3]; ph = []
        for (a, n), (b, _) in zip(s.marks, s.marks[1:]):
            q = [x for x in S if a+.5 < x[0] <= b+.5]; ph.append(dict(phase=n, sec=round(b-a, 1), cores=round(sum(x[1] for x in q)/len(q), 2) if q else None, gb=max((x[2] for x in q), default=None)))
        model = next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), '?')
        r = dict(tag=s.tag, cpus=os.cpu_count(), cpu=model, mem_gb=round(int(open('/proc/meminfo').readline().split()[1])/1048576, 1), sec=round(time.time()-s.t0, 1),
                 cores=round(sum(x[1] for x in S)/max(1, len(S)), 2), peak_gb=max((x[2] for x in S), default=None), phases=ph, **extra)
        json.dump(r, open(f'{s.out}/{s.tag}.json', 'w'))

def today(piece, maps, out, rest):
    """fine.py unchanged, one map after the other; its own printed lines are the phase marks"""
    w = Watch(out, 'today_'+piece)
    for what in maps:
        w.mark(what+': start of Blender, game model')
        p = subprocess.Popen([sys.executable, '-u', os.path.join(R, 'tools', 'fine.py'), 'bake', piece, what, '--out', out, *rest], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
        for l in p.stdout:
            if l.startswith('HIGH'): print(l.strip()); w.mark(what+': first bake call')
            elif l.startswith('BAKED'): a = l.split(); w.mark(what+(': saving' if a[2] == a[4] else f': bake call {int(a[2])+1}'))
            elif 'rror' in l: print(l.strip())
        if p.wait(): sys.exit('fine.py failed')
    w.done(dict(maps=maps))

# ---- the high model: numpy part by part, so parts can be built beside each other
def prep(name, V, F, U, X, S, M, K, tone):
    """the arithmetic of fine.make, without Blender"""
    import numpy as np, fine
    V = V*fine.AGE.get('scale', 1); P = V[F]; fn = np.cross(P[:, 2]-P[:, 0], P[:, 3]-P[:, 1]); _, k = np.unique(K, axis=0, return_inverse=True); k = k.ravel(); N = np.zeros((k.max()+1, 3))
    for c in range(4):
        for a in range(3): N[:, a] += np.bincount(k[F[:, c]], fn[:, a], len(N))
    N = N[k]; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    dead = np.array([(F[:, i] == F[:, (i+1) % 4]) | (np.abs(P[:, i]-P[:, (i+1) % 4]).max(1) < 1e-9) for i in range(4)]).T
    keep = np.ones(F.shape, bool); keep[dead] = False; ok = keep.sum(1) >= 3; F, keep, M = F[ok], keep[ok], M[ok]; cnt = keep.sum(1); L = F[keep]
    attr = [S[:, i*3:i*3+3].astype(np.float32).ravel() for i in range(len(fine.ATTR))]
    return (name, V.astype(np.float32).ravel(), L.astype(np.int32), np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int32), M.astype(np.int32), U[L].astype(np.float32).ravel(), np.c_[X, np.zeros(len(X))].astype(np.float32).ravel(), attr, N.astype(np.float32), tone)

def build(d):
    """the Blender half of fine.make"""
    import bpy, fine, numpy as np
    name, co, L, start, M, uv, suv, attr, N, tone = d
    me = bpy.data.meshes.new(name); me.vertices.add(len(co)//3); me.vertices.foreach_set('co', co); me.loops.add(len(L)); me.loops.foreach_set('vertex_index', L); me.polygons.add(len(start)); me.polygons.foreach_set('loop_start', start); me.polygons.foreach_set('material_index', M); me.update(calc_edges=True)
    me.uv_layers.new(name='UVMap').data.foreach_set('uv', uv); me.attributes.new('suv', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', suv)
    for q, a in zip(fine.ATTR, attr): me.attributes.new(q, 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', a)
    me.polygons.foreach_set('use_smooth', np.ones(len(start), bool)); me.normals_split_custom_set_from_vertices(N); o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); o['tone'] = float(tone[0]); o['grey'] = float(tone[1]); return o

PARTS = None
def one_part(job):
    i, step, folder = job
    import fine
    fine.make = prep
    if 'shapes' in sys.modules: sys.modules['shapes'].make = prep          # it keeps a name of its own for make
    q = PARTS[i]; r = [x.mesh(step, True, f'high_{i:02d}_o{n}')[0] for n, x in enumerate(q.over or [q])]+[x.mesh(.0004, True, f'high_{i:02d}_{n+1}')[0] for n, x in enumerate(q.extra)]
    f = f'{folder}/part{i}.pkl'; pickle.dump(r, open(f, 'wb'), protocol=5); return i, f

def high(parts, step, mats, procs):
    global PARTS
    import multiprocessing as mp, fine
    PARTS = parts; folder = f'/dev/shm/high{os.getpid()}'; os.makedirs(folder, exist_ok=True); got = {}
    if procs > 1:
        order = sorted(range(len(parts)), key=lambda i: -sum(float(v) for v in getattr(parts[i], 'size', (1, 1))[:2])*(1+len(parts[i].over or [])))
        with mp.get_context('fork').Pool(procs) as pool:
            for i, f in pool.map_async(one_part, [(i, step, folder) for i in order], chunksize=1).get(3000): got[i] = f
    else:
        make = fine.make
        for i in range(len(parts)): got[i] = one_part((i, step, folder))[1]
        fine.make = make
        if 'shapes' in sys.modules: sys.modules['shapes'].make = make
    H = []; tri = 0
    for i in range(len(parts)):
        r = pickle.load(open(got[i], 'rb')); os.remove(got[i]); H.append([build(d) for d in r])
        for o in H[-1]: [o.data.materials.append(m[0]) for m in mats]; tri += sum(len(p.vertices)-2 for p in o.data.polygons) if len(o.data.polygons) < 5000 else 2*len(o.data.polygons)
    return H, tri

# ---- baking jobs
def box(o):
    import numpy as np
    c = np.empty(len(o.data.vertices)*3, np.float32); o.data.vertices.foreach_get('co', c); c = c.reshape(-1, 3); return c.min(0), c.max(0)

def apart(a, b):
    import numpy as np
    return float(np.linalg.norm(np.maximum(0, np.maximum(a[0]-b[1], b[0]-a[1]))))

# how far a ray from the surface of the source can still meet something: nothing for the normal map, the AO node of materials() (.040), the world's AO (.25)
REACH = dict(colour=.048, roughness=.048, normal=0.0, occlusion=.265)

def work(cfg, jobs, out, tag, times):
    """the scene is loaded: bake these (map, entry) jobs, keep what was touched"""
    import bpy, numpy as np
    sc = bpy.context.scene; px = cfg['px']; todo = cfg['todo']; mats = [m for m in bpy.data.materials if 'x' in m]
    by = {m.name: m for m in mats}
    hi = [o for o in sc.objects if o.name.startswith('high_')]; B = {o.name: box(o) for o in hi} if cfg['cull'] else None
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.use_denoising = False; sc.cycles.seed = cfg['seed']
    sc.render.use_persistent_data = cfg['persist']
    # fine.py leaves Blender's adaptive sampling on (noise limit .01): it, not the sample count, then ends the occlusion bake
    if cfg['noadapt']: sc.cycles.use_adaptive_sampling = False
    if cfg['noise']: sc.cycles.adaptive_threshold = cfg['noise']
    if cfg['tile']: sc.cycles.tile_size = cfg['tile']
    if cfg['threads']: sc.render.threads_mode = 'FIXED'; sc.render.threads = cfg['threads']
    w = bpy.data.worlds.new('w'); sc.world = w; w.light_settings.distance = .25
    low = [bpy.data.objects[n] for n, _ in todo]
    if cfg['aos']:
        for m in mats:
            for n in m.node_tree.nodes:
                if n.type == 'AMBIENT_OCCLUSION': n.samples = cfg['aos']
    # one strip of the map per machine: the UVs are moved so that the strip fills a flat picture; the shapes and tangents stay
    GUARD = 8; y0, y1 = cfg['strip'] or (0, px); tall = y1-y0+2*GUARD if cfg['strip'] else px
    if cfg['strip']:
        for o in {x.name: x for x in low}.values():
            # a second UV layer for the placing only: the tangents are still read from the first, so that a strip is shaded exactly like the whole
            me = o.data; uv = np.empty(len(me.loops)*2, np.float32); me.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2); uv[:, 1] = (uv[:, 1]*px-y0+GUARD)/tall
            me.uv_layers.new(name='strip').data.foreach_set('uv', uv.ravel()); me.uv_layers.active_index = 0; me.uv_layers[0].active_render = True
    for o in sc.objects:
        if o.name.startswith(('game_', 'nail_')): o.hide_render = True
    b = sc.render.bake; b.use_selected_to_active = True; b.cage_extrusion = cfg['cage']; b.max_ray_distance = max(.035, 2.5*b.cage_extrusion); b.margin = 4; b.margin_type = 'EXTEND'; b.use_clear = False
    gm = bpy.data.materials.new('game'); gm.use_nodes = True; t = gm.node_tree; t.nodes.clear(); tx = t.nodes.new('ShaderNodeTexImage'); t.nodes.active = tx
    for o in [x for x in sc.objects if x.name.startswith(('game_', 'nail_'))]:
        o.data.materials.clear(); o.data.materials.append(gm); o.data.polygons.foreach_set('material_index', np.zeros(len(o.data.polygons), np.int32))
    for what in MAPS:
        mine = [e for m, e in jobs if m == what]
        if not mine: continue
        for name in cfg['materials']:
            m = bpy.data.materials[name]; n = m.node_tree.nodes; out_ = next(x for x in n if x.type == 'OUTPUT_MATERIAL'); em = next(x for x in n if x.type == 'EMISSION'); pb = next(x for x in n if x.type == 'BSDF_PRINCIPLED')
            sock = pb.inputs['Base Color' if what == 'colour' else 'Roughness']
            if what in ('colour', 'roughness'):
                if what == 'roughness' and 'orm' in n: m.node_tree.links.new(n['orm'].outputs[0], em.inputs[0])
                elif sock.links: m.node_tree.links.new(sock.links[0].from_socket, em.inputs[0])
                else:
                    for l in list(em.inputs[0].links): m.node_tree.links.remove(l)
                    v = sock.default_value; em.inputs[0].default_value = tuple(v) if what == 'colour' else (v, v, v, 1)
                m.node_tree.links.new(em.outputs[0], out_.inputs[0])
            else: m.node_tree.links.new(pb.outputs[0], out_.inputs[0])
        if cfg['lean'] and what in ('normal', 'occlusion'):      # colour and roughness cannot change these two maps, but were worked out at every sample
            for name in cfg['materials']:
                m = bpy.data.materials[name]; pb = next(x for x in m.node_tree.nodes if x.type == 'BSDF_PRINCIPLED')
                for k_ in ('Base Color', 'Roughness'):
                    for l in list(pb.inputs[k_].links): m.node_tree.links.remove(l)
        sc.cycles.samples = cfg['samples'][what]
        im = bpy.data.images.new(what, px, tall, alpha=True, float_buffer=False); im.colorspace_settings.name = 'sRGB' if what == 'colour' else 'Non-Color'
        im.pixels.foreach_set(np.zeros(px*tall*4, np.float32)); tx.image = im
        for e in mine:
            a = time.time(); o = low[e]; src = [bpy.data.objects[n] for n in todo[e][1]]; seen = len(hi)
            if cfg['cull']:
                r = REACH[what]; names = {x.name for x in src}; sb = (np.min([B[n][0] for n in names], 0), np.max([B[n][1] for n in names], 0)); seen = 0
                for x in hi:
                    hide = x.name not in names and (what == 'normal' or apart(B[x.name], sb) > r); x.hide_render = hide; seen += not hide
            for q in sc.objects: q.select_set(False)
            o.hide_render = False; [q.select_set(True) for q in src]; o.select_set(True); bpy.context.view_layer.objects.active = o
            bpy.ops.object.bake(type={'normal': 'NORMAL', 'occlusion': 'AO'}.get(what, 'EMIT'), uv_layer='strip' if cfg['strip'] else ''); o.hide_render = True
            times.append(dict(map=what, entry=e, start=round(a, 1), sec=round(time.time()-a, 2), seen=seen))
        v = np.empty(px*tall*4, np.float32); im.pixels.foreach_get(v); v = np.rint(v*255).astype(np.uint8).reshape(-1, 4)
        if cfg['strip']: v = v[GUARD*px:(GUARD+y1-y0)*px]
        at = np.flatnonzero(v.any(1))
        np.savez_compressed(f'{out}/{tag}_{what}.npz', at=at+y0*px, v=v[at]); bpy.data.images.remove(im)

def split_up(jobs, cost, n):
    """the longest first, each to whoever has least"""
    load = [0.0]*n; got = [[] for _ in range(n)]
    for j in sorted(jobs, key=lambda j: (-cost[j], j)):
        k = load.index(min(load)); got[k].append(j); load[k] += cost[j]
    return got

def bake(piece_name, maps, out, o):
    w = Watch(out, o['tag']); w.mark('import')
    import bpy, numpy as np, fine
    w.mark('game model and materials')
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; piece = fine.load(piece_name); px = piece.get('PX', o['px']); parts = piece['parts'](); L, k = fine.low(parts, px)
    g = k*2048/px; step = o['step'] if o['fixed'] else max(o['step'], (.9 if g > 700 else 1.4)/g)
    mats = fine.materials(piece['WOOD'], piece['FOOT'], 1, piece.get('BARK', False), piece.get('CLAY', False), piece.get('STONE', False))
    w.mark('scans'); fine.scan(piece['WOOD'], 'disp.png'); fine.scan('TreeEnd004', 'TreeEnd004_2K-JPG_Displacement.jpg')
    if piece.get('BARK', False): fine.scan(fine.BARK, 'disp.png')
    w.mark('high model'); H, tri = high(parts, step, mats, o['build'])
    if o['blendtest']:
        # what it would cost to build the high model once and hand it to the others as a file
        R_ = {}
        for name, pack in (('plain', False), ('packed', True)):
            w.mark('save '+name); f = f'{out}/{name}.blend'; a = time.time(); bpy.ops.wm.save_as_mainfile(filepath=f, compress=pack, copy=True); R_[name] = dict(save_sec=round(time.time()-a, 1), mb=round(os.path.getsize(f)/1e6))
            w.mark('load '+name); r = subprocess.run([sys.executable, ME, 'load', f], capture_output=True, text=True, check=True); R_[name]['load_sec'] = float(r.stdout.split('LOAD ')[1].split()[0])
        os.remove(f'{out}/plain.blend'); w.done(dict(piece=piece_name, triangles_high=tri, px=px, blend=R_)); return
    one = next(((i, 1) for i, q in enumerate(parts) if q.extra), None)
    todo = [(L[i], H[i]) for i in range(len(parts))]+([(L[len(parts)], [H[one[0]][-len(parts[one[0]].extra)]])] if one else [])
    samples = dict(colour=16, roughness=12, normal=24, occlusion=160*2048//px); samples.update(o['samples'])
    cfg = dict(px=px, cull=o['cull'], seed=o['seed'], persist=o['persist'], tile=o['tile'], threads=o['threads'], cage=piece.get('CAGE', .010), samples=samples,
               todo=[(a.name, [x.name for x in b]) for a, b in todo], materials=[x[0].name for x in mats], lean=o['lean'], aos=o['aos'], noadapt=o['noadapt'], noise=o['noise'], strip=None)
    # what a job will cost: pixels on the map times samples, plus a fixed part for bringing the triangles in
    def area(ob):
        me = ob.data; uv = np.empty(len(me.loops)*2, np.float32); me.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2); s = 0.0
        for p in me.polygons:
            q = uv[p.loop_start:p.loop_start+p.loop_total]; s += abs(float(np.dot(q[:, 0], np.roll(q[:, 1], 1))-np.dot(q[:, 1], np.roll(q[:, 0], 1))))/2
        return s*px*px
    A = [area(a) for a, _ in todo]; T = [sum(len(x.data.polygons) for x in b) for _, b in todo]; allT = sum(len(x.data.polygons) for b in H for x in b)
    jobs = [(m, e) for m in maps for e in range(len(todo))]
    cost = {(m, e): A[e]*samples[m]*dict(colour=4.0, roughness=4.0, normal=1.0, occlusion=1.0)[m]*4e-6 + 3e-6*(T[e] if o['cull'] and m == 'normal' else allT) + .5 for m, e in jobs}
    i, n = o['share']; mine = split_up(jobs, cost, n)[i]
    if o['strips']:
        # boundaries at equal shares of covered pixels, counted row by row
        rows = np.zeros(px); span = []
        for a, _ in todo:
            me = a.data; uv = np.empty(len(me.loops)*2, np.float32); me.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2); span.append((float(uv[:, 1].min())*px, float(uv[:, 1].max())*px))
            for p in me.polygons:
                q = uv[p.loop_start:p.loop_start+p.loop_total]*px; ar = abs(float(np.dot(q[:, 0], np.roll(q[:, 1], 1))-np.dot(q[:, 1], np.roll(q[:, 0], 1))))/2; lo = max(0, int(q[:, 1].min())); hi = min(px, int(q[:, 1].max())+1); rows[lo:hi] += ar/max(1, hi-lo)
        for lo, hi in span:          # each entry that reaches into a strip costs that machine about 13 s of calls: as much as 40,000 pixels
            lo = max(0, int(lo)); hi = min(px, int(hi)+1); rows[lo:hi] += 40000/max(1, hi-lo)
        c = np.cumsum(rows+1e-3); i, n = o['strips']; edges = [0]+[int(np.searchsorted(c, c[-1]*k_/n)) for k_ in range(1, n)]+[px]; y0, y1 = edges[i], edges[i+1]; cfg['strip'] = (y0, y1)
        mine = [(m, e) for m, e in jobs if span[e][1] > y0-8 and span[e][0] < y1+8]
    if o['limit']: mine = sorted(mine)[:o['limit']]
    extra = dict(piece=piece_name, triangles_high=tri, px=px, step=step, pixels_a_metre=round(k), entries=len(todo), jobs=len(mine), share=f'{(o["strips"] or o["share"])[0]+1} of {(o["strips"] or o["share"])[1]}', opts={k_: o[k_] for k_ in ('procs', 'build', 'cull', 'persist', 'tile', 'threads', 'seed', 'lean', 'aos', 'strips', 'noadapt', 'noise')}, samples=samples)
    times = []
    if o['procs'] <= 1:
        w.mark('baking'); work(cfg, mine, out, o['tag'], times)
    else:
        w.mark('saving the scene'); blend = f'/dev/shm/{o["tag"]}.blend'; bpy.ops.wm.save_as_mainfile(filepath=blend, compress=False); extra['blend_mb'] = round(os.path.getsize(blend)/1e6)
        shares = split_up(mine, cost, o['procs']); P = []
        cfg['threads'] = o['threads'] or max(1, math.ceil(os.cpu_count()/o['procs']))
        w.mark('baking')
        for k_, s in enumerate(shares):
            if not s: continue
            spec = f'{out}/{o["tag"]}_p{k_}.spec'; json.dump(dict(cfg=cfg, jobs=s, blend=blend, tag=f'{o["tag"]}-{k_}', out=out), open(spec, 'w'))
            P.append((spec, subprocess.Popen([sys.executable, ME, 'work', spec], stdout=subprocess.DEVNULL)))
        for spec, p in P:
            if p.wait(): sys.exit('a bake process failed: '+spec)
            r = json.load(open(spec+'.times')); times += r['times']; extra.setdefault('load_sec', []).append(r['load']); os.remove(spec); os.remove(spec+'.times')
        os.remove(blend)
    w.done(dict(extra, calls=times, area=[round(a) for a in A], tris=T))

def merge(piece, out, dirs):
    import bpy, numpy as np
    bpy.ops.wm.read_factory_settings(use_empty=True)
    files = [f for d in dirs for f in glob.glob(d+'/*.npz')]; cov = {}
    px = next(json.load(open(f))['px'] for d in dirs for f in glob.glob(d+'/*.json') if '"px"' in open(f).read())
    for what in MAPS:
        F = [f for f in files if f.endswith(f'_{what}.npz')]
        if not F: continue
        v = np.zeros((px*px, 4), np.uint8); v[:, 3] = 255; n = np.zeros(px*px, np.uint8); clash = 0
        for f in sorted(F):
            z = np.load(f); at = z['at']; clash += int((n[at] > 0).sum()); n[at] = 1; v[at] = z['v']
        im = bpy.data.images.new(what, px, px, float_buffer=False); im.colorspace_settings.name = 'sRGB' if what == 'colour' else 'Non-Color'
        im.pixels.foreach_set((v.astype(np.float32)/255).ravel()); im.filepath_raw = f'{out}/{piece}_{what}.png'; im.file_format = 'PNG'; im.save()
        cov[what] = dict(pieces=len(F), covered=int(n.sum()), written_twice=clash)
    json.dump(cov, open(f'{out}/{piece}_merge.json', 'w'))

def plan():
    """fine/split.txt: id machines command piece maps [options]; +look = also join the model and draw it"""
    return [l.split() for l in open(os.path.join(R, 'fine', 'split.txt')) if l.strip() and not l.startswith('#')]

def matrix():
    J = []
    for i, n, *args in plan():
        how = '--strips' if '+strips' in args else '--share'; args = [x for x in args if x not in ('+look', '+strips')]
        for k in range(int(n)): J.append(dict(id=i, n=k+1, args=' '.join(args+([] if args[0] == 'today' else [how, f'{k+1}/{n}']))))
    print('matrix='+json.dumps(dict(include=J)))

def blender(*c):
    r = subprocess.run([sys.executable, *c], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    return '\n'.join(l[:300] for l in r.stdout.splitlines() if l.startswith(('JOINED', 'DENS', 'GATE')) or 'Error' in l or r.returncode and 'File ' in l)

def collect(inp, out):
    """the artifacts of all machines: join the parts, compare with fine.py's own maps, draw what asks for it"""
    import shutil
    P = plan(); ref = {}
    for i, n, cmd, piece, *_ in P:
        d = f'{out}/{i}'; os.makedirs(d, exist_ok=True); A = sorted(glob.glob(f'{inp}/r-{i}-*')) or ([inp] if len(P) == 1 else [])      # download-artifact puts a single artifact straight into the root
        for a in A:
            for f in glob.glob(a+'/*'):
                if not f.endswith(('.npz', '.blend')): shutil.copy(f, d)
        if cmd == 'bake' and any(glob.glob(x+'/*.npz') for x in A): print(i, blender(ME, 'merge', piece, '--out', d, *A), flush=True)
        if cmd == 'today' and glob.glob(d+'/*.png'): ref.setdefault(piece, []).append(d)
    for piece, D in ref.items():
        d = D[0]
        for e in D[1:]:
            for f in glob.glob(e+'/*.png'): shutil.copy(f, d)
    for i, n, cmd, piece, *rest in P:
        d = f'{out}/{i}'
        if cmd == 'bake' and piece in ref: print(i, blender(ME, 'diff', ref[piece][0], d, piece, '--out', f'{d}/{piece}_diff.json'), flush=True)
        if '+look' in rest and all(os.path.exists(f'{d}/{piece}_{m}.png') for m in MAPS):
            px = next(json.load(open(f))['px'] for f in glob.glob(d+'/*.json') if '"px"' in open(f).read())
            print(i, blender(os.path.join(R, 'tools', 'fine.py'), 'join', piece, '--out', d, '--px', str(px)), flush=True)
            wrap = '/tmp/blender'; open(wrap, 'w').write('#!/bin/bash\nwhile [ "$1" != -P ]; do shift; done; s="$2"; shift 2; [ "$1" = -- ] && shift; exec bash setup/run.sh "$s" "$@"\n'); os.chmod(wrap, 0o755)
            subprocess.run([sys.executable, os.path.join(R, 'tools', 'trial.py'), piece, d, 'baked'], env=dict(os.environ, BLENDER=wrap), timeout=1500)
            for f in glob.glob(d+'/*.glb'): os.remove(f)

def pixels(path):
    import bpy, numpy as np
    im = bpy.data.images.load(path); im.colorspace_settings.name = 'Non-Color'; w, h = im.size; a = np.empty(w*h*4, np.float32); im.pixels.foreach_get(a); bpy.data.images.remove(im); return np.rint(a.reshape(h, w, 4)[..., :3]*255).astype(np.int16)

def diff(a, b, piece, file):
    import numpy as np
    r = {}
    for what in MAPS:
        p, q = [f'{d}/{piece}_{what}.png' for d in (a, b)]
        if not (os.path.exists(p) and os.path.exists(q)): continue
        x, y = pixels(p), pixels(q)
        if x.shape != y.shape: r[what] = 'other size'; continue
        d = np.abs(x-y).max(2); used = (x.sum(2) > 0) | (y.sum(2) > 0); u = d[used]
        r[what] = dict(largest=int(d.max()), mean=round(float(u.mean()), 4), share_off=round(float((u > 0).mean()), 5), share_over_2=round(float((u > 2).mean()), 5), share_over_8=round(float((u > 8).mean()), 6), pixels=int(used.sum()))
    json.dump(r, open(file, 'w'))

if __name__ == '__main__':
    a = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else sys.argv[1:]
    if a[0] == 'sample': sample(a[1]); sys.exit(0)
    if a[0] == 'load':
        t = time.time(); import bpy
        bpy.ops.wm.open_mainfile(filepath=a[1]); print('LOAD', round(time.time()-t, 1)); sys.exit(0)
    if a[0] == 'work':
        t = time.time(); import bpy
        s = json.load(open(a[1])); bpy.ops.wm.open_mainfile(filepath=s['blend']); load = round(time.time()-t, 1); times = []
        work(s['cfg'], [tuple(j) for j in s['jobs']], s['out'], s['tag'], times); json.dump(dict(times=times, load=load), open(a[1]+'.times', 'w')); sys.exit(0)
    def opt(n, d=None):
        if n not in a: return d
        i = a.index(n); v = a[i+1]; del a[i:i+2]; return v
    def flag(n):
        if n not in a: return False
        a.remove(n); return True
    if a[0] == 'matrix': matrix(); sys.exit(0)
    if a[0] == 'collect': collect(a[1], a[2]); sys.exit(0)
    out = os.path.abspath(opt('--out', 'results')); os.makedirs(out, exist_ok=True)
    if a[0] == 'merge': merge(a[1], out, a[2:]); sys.exit(0)
    if a[0] == 'diff': diff(a[1], a[2], a[3], out); sys.exit(0)
    if a[0] == 'today': today(a[1], a[2].split(','), out, a[3:]); sys.exit(0)
    share = opt('--share', '1/1').split('/'); strips = opt('--strips')
    o = dict(blendtest=flag('--blendtest'), noadapt=flag('--noadapt'), noise=float(opt('--noise', 0)), lean=flag('--lean'), aos=int(opt('--aos', 0)), strips=(int(strips.split('/')[0])-1, int(strips.split('/')[1])) if strips else None, share=(int(share[0])-1, int(share[1])), procs=int(opt('--procs', 1)), build=int(opt('--build', 1)), cull=flag('--cull'), persist=flag('--persist'), fixed=flag('--fixed'), tile=int(opt('--tile', 0)), threads=int(opt('--threads', 0)), seed=int(opt('--seed', 1)), px=int(opt('--px', 2048)), step=float(opt('--step', .001)), limit=int(opt('--limit', 0)),
             samples={k: int(v) for k, v in (q.split('=') for q in opt('--samples', '').split(',') if q)})
    o['tag'] = opt('--tag', 'bake')+f'-{(o["strips"] or o["share"])[0]}'
    bake(a[1], MAPS if a[2] == 'all' else a[2].split(','), out, o)
