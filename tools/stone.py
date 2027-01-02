"""Stones: a rounded block, made lumpy and then broken along flat planes. Hard faces and hard edges, not noise alone."""
import math, os, bpy, numpy as np
from fine import AGE, Part, noise, SCANS, STONE, STONEW

def rock(size, pos, seed, life, yaw=0.0, tilt=(0, 0), cuts=8, deep=(.74, .96), lump=.07, flat=(), upright=False, level=1.0, edge=.018, tone=1.0, grey=0.0, grid=.045, warp=None, tool=None, press=None, sockets=(), **k):
    """size x y z in metres; flat = faces that stay plain, as (axis, side); upright = only upright breaks (a slab keeps its two faces); warp = own place instead of pos and yaw; press = a last change of shape"""
    size = np.asarray(size, float); h = size/2; R = np.random.default_rng(seed*101+7); P = []
    while len(P) < cuts:
        n = R.normal(0, 1, 3)
        if upright: n[2] = 0
        n /= np.linalg.norm(n)
        if any(n[a]*s > .45 for a, s in flat): continue
        P.append((n, float(R.uniform(*deep))*float(np.abs(n)@h)))
    def form(p):
        w = np.ones(len(p))
        for a, s in flat: w *= np.clip((h[a]-s*p[:, a])/.05, 0, 1)
        q = p*(1+(lump*noise(p, 4.5, seed)+.55*lump*noise(p, 12, seed+1)+.25*lump*noise(p, 31, seed+2))*w*np.minimum(1, .12/h.min()))[:, None]
        q[:, 2] = p[:, 2]+(q[:, 2]-p[:, 2])*level
        near = np.zeros(len(p))
        for n, d in P:
            v = q@n; q = q*np.where(v > d, d/np.maximum(v, 1e-9), 1)[:, None]
        for n, d in P: near += np.clip(1-np.abs(q@n-d)/.007, 0, 1)
        e = np.clip(near-.9, 0, 1)
        if press is not None: q = press(q)
        for x, y, b, d in sockets:      # a square hole in the top, b = half its side: its edges lie on the grid lines given below
            top = p[:, 2] > h[2]-.02; a = np.maximum(np.abs(p[:, 0]-x), np.abs(p[:, 1]-y)); w = np.clip((b+.03-a)/.02, 0, 1)*top; q[:, :2] += (p[:, :2]-q[:, :2])*w[:, None]; q[:, 2] -= d*np.clip((b+.0035-a)/.0035, 0, 1)*top
        return q, e
    if warp is None:
        a, (tx, ty) = math.radians(yaw), np.radians(tilt)
        Z = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]); X = np.array([[1, 0, 0], [0, math.cos(tx), -math.sin(tx)], [0, math.sin(tx), math.cos(tx)]]); Y = np.array([[math.cos(ty), 0, math.sin(ty)], [0, 1, 0], [-math.sin(ty), 0, math.cos(ty)]]); M = Z@Y@X; o = np.asarray(pos, float)
        warp = lambda p: p@M.T+o
    part = Part('rock', tuple(size), warp, seed, mat='stone', edge=edge, form=form, tone=(tone, grey), life=life, tool=tool, cracks=0, dents=0, wander=0, **k); part.grid = grid; part.lines = {i: [v[i]+t for v in sockets for t in (-v[2]-.03, -v[2]-.0035, -v[2], v[2], v[2]+.0035, v[2]+.03)] for i in (0, 1)} if sockets else {}
    return part

def sit(P):
    """the whole group onto the ground: its lowest point comes to 0"""
    lo = min(float(q.warp(q.surf(g[0], g[1].reshape(-1, 3), True)[0].astype(np.float64))[:, 2].min()) for q in P for g in q.grids(.02, False))
    for q in P: q.warp = lambda p, f=q.warp: f(p)-(0, 0, lo)
    return P

def shade(v):
    """the look of pale limestone; grey = darker and greyer, tone = lightness. Box projected, so it needs no seams. v = what materials() has at hand"""
    g, geo, loc, grey, tone, bleach, polish, dark, edge, fine, ao, blot, cav, grime, foot, z, big = (v[k] for k in 'g geo loc grey tone bleach polish dark edge fine ao blot cav grime foot z big'.split())
    def box(file, data): x = g.n('ShaderNodeTexImage', projection='BOX', projection_blend=.12); x.image = bpy.data.images.load(os.path.join(SCANS, STONE, file), check_existing=True); x.interpolation = 'Cubic'; x.image.colorspace_settings.name = 'Non-Color' if data else 'sRGB'; g.l(g.vec(loc, (1/STONEW,)*3), x.inputs[0]); return x.outputs[0]
    c = g.hsv(box('diff.jpg', False), g.m('SUBTRACT', 1.0, grey), tone); r = g.m('ADD', g.m('MULTIPLY', box('rough.jpg', True), .35), .55); hs = box('disp.png', True)
    K = lambda f, col, rr, k=1.0: (g.mix(g.m('MULTIPLY', f, k), c, col), g.m('ADD', g.m('MULTIPLY', r, g.m('SUBTRACT', 1, g.m('MULTIPLY', f, k))), g.m('MULTIPLY', g.m('MULTIPLY', f, k), rr)))
    c = g.mix(1.0, c, g.mix(g.ramp(g.noise(4.3, 5), .36, .64), (.80, .78, .76), (1.16, 1.14, 1.10)), 'MULTIPLY'); c = g.mix(g.m('MULTIPLY', g.ramp(g.noise(11, 6, None, .7), .54, .70), .55), c, g.mix(1.0, c, (1.15, .86, .60), 'MULTIPLY'))
    # grain that the eye reads from 1 m: crystals and pores of 3 to 8 mm, pale flecks of 2 mm
    c = g.mix(1.0, c, g.mix(g.ramp(g.noise(130, 4, None, .65), .40, .60), (.80, .79, .77), (1.17, 1.16, 1.14)), 'MULTIPLY'); c = g.mix(g.m('MULTIPLY', g.ramp(g.noise(300, 2), .62, .70), .45), c, (.66, .63, .57))
    c = g.mix(g.m('MULTIPLY', g.ramp(g.noise(34, 6), .57, .66), .6), c, g.mix(1.0, c, (.48, .47, .45), 'MULTIPLY')); c = g.mix(g.m('MULTIPLY', g.ramp(g.noise(420, 2), .62, .70), .6), c, (.07, .06, .05))
    up = g.n('ShaderNodeSeparateXYZ'); g.l(geo.outputs['Normal'], up.inputs[0]); up = up.outputs[2]
    lich = g.m('MULTIPLY', g.ramp(g.noise(17, 8, None, .75), .575, .61), g.ramp(g.noise(2.2, 3), .42, .60)); c, r = K(g.m('MULTIPLY', lich, g.ramp(up, -.1, .5, .35, 1)), g.mix(g.ramp(g.noise(160, 3), .4, .6), (.40, .42, .33), (.62, .62, .52)), .92, .85)
    c, r = K(g.m('MULTIPLY', g.ramp(g.noise(29, 6, None, .7), .66, .68), g.ramp(g.noise(3.4, 2), .52, .62)), (.55, .28, .045), .9, .75)
    c, r = K(bleach, (.78, .71, .56) if 'mill' in AGE.get('looks', ()) else g.hsv(c, .6, 1.35), .93, .9)  # the hand mill: flour; c, r = K(polish, g.hsv(c, 1.1, 1.12), .42, .85); c, r = K(dark, g.mix(1.0, c, (.46, .45, .42), 'MULTIPLY'), .6, .85)
    worn = g.m('MULTIPLY', g.ramp(edge, .25, .9), g.ramp(fine, .36, .6, .3, 1)); c, r = K(worn, g.hsv(c, .8, 1.3), .8, .55)
    c, r = K(g.m('MULTIPLY', g.ramp(ao.outputs['AO'], .95, .35), g.ramp(blot, .25, .62, .55, 1)), (.085, .065, .042), .95, .85); c, r = K(cav, (.11, .09, .065), .95, .7)
    c, r = K(g.m('MULTIPLY', grime, g.ramp(fine, .25, .6, .6, 1)), g.mix(g.ramp(blot, .4, .6), (.085, .062, .040), (.20, .155, .10)), .95, .9)
    if foot: wet = g.ramp(g.m('ADD', z, g.m('MULTIPLY', g.m('SUBTRACT', big, .5), foot*2.2)), foot*1.25, foot*.45); c, r = K(wet, g.mix(1.0, c, (.55, .48, .38), 'MULTIPLY'), .8, .85)
    # fine cracks: thin lines of broken cells, only in patches; chips along the broken edges, fresh and pale inside
    warp = g.n('ShaderNodeVectorMath', operation='ADD'); g.l(g.vec(loc, (26, 26, 26)), warp.inputs[0]); g.l(g.vec(g.n('ShaderNodeTexNoise').outputs['Color'], (2.4, 2.4, 2.4)), warp.inputs[1])
    vor = g.n('ShaderNodeTexVoronoi', feature='DISTANCE_TO_EDGE'); g.l(warp.outputs[0], vor.inputs['Vector']); vor.inputs['Scale'].default_value = .55
    crack = g.m('MULTIPLY', g.ramp(vor.outputs['Distance'], .016, .004), g.ramp(g.noise(4.5, 3), .58, .66)); c, r = K(crack, g.mix(1.0, c, (.45, .43, .40), 'MULTIPLY'), .95, .8)
    chip = g.m('MULTIPLY', g.ramp(g.noise(75, 3), .50, .56), g.ramp(edge, .15, .7)); c, r = K(chip, g.hsv(c, .85, 1.28), .9, .75)
    hi = g.m('ADD', g.m('ADD', g.m('MULTIPLY', hs, .8), g.m('MULTIPLY', g.noise(260, 3), .25)), g.m('MULTIPLY', g.noise(95, 4), .22)); hi = g.m('SUBTRACT', g.m('SUBTRACT', hi, g.m('MULTIPLY', crack, .35)), g.m('MULTIPLY', chip, .45)); d = .004
    return c, r, hi, d
