"""A round flat loaf, scored into eight parts before baking."""
import os, sys
for _d in ('tools', 'fine'): sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d))
import math, numpy as np
from trough import vn, fbm, ss, smax, smin, log
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CLAY, CAGE = 'wood_planks', 0, True, .012
def parts():
    l = Life(113); r = lambda w: np.hypot(w[:, 0], w[:, 1]); l.add(DARK, lambda w, n: .75*np.clip(noise(w, 16, 2)*1.4+(w[:, 2]-.050)*22, 0, 1), 0, .5).add(BLEACH, lambda w, n: .7*np.clip(noise(w, 28, 3)*1.8-.2, 0, 1)*(w[:, 2] > .02)).add(DARK, lambda w, n: .8*np.clip(1-w[:, 2]/.010, 0, 1))
    def cut(p, n):
        a = np.arctan2(p[:, 1], p[:, 0])+.04*noise(p, 30, 4); d = np.abs(((a+math.pi/8) % (math.pi/4))-math.pi/8)*np.hypot(p[:, 0], p[:, 1]); top = np.clip((p[:, 2]-.030)/.012, 0, 1); return -.0085*np.exp(-(d/.0045)**2)*top+.0022*noise(p, 55, 5)+.0009*noise(p, 190, 6)
    def form(p): q = p.copy(); a = np.arctan2(p[:, 1], p[:, 0]); q[:, :2] *= (1+.03*np.cos(2*a+1)+.018*np.cos(3*a))[:, None]; d = np.abs(((a+math.pi/8) % (math.pi/4))-math.pi/8)*np.hypot(p[:, 0], p[:, 1]); q[:, 2] -= .0050*np.exp(-(d/.012)**2)*np.clip((p[:, 2]-.030)/.012, 0, 1); return q
    O = soft([(.085, 0), (.110, .008), (.120, .024), (.112, .040), (.085, .052), (.045, .058), (.004, .060)], 3)
    S = Lathe(O, .012, .006, 1131, (1.0, .85), l, form=form, segs=(34, 3), around=96, ridges=.0, detail=cut); return [S, Part('cyl', (.010, .0100), at((0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 0, .0462)), 1132, mat='clay', life=l, edge=.003, around=24, tone=(1.0, .85), cracks=0)]


# ==================== the baker's bread ====================
# python fine/loaf.py bread_<what> <out folder>   (Blender's Python; see tools/trial.py)
#   bread_try_a .. e : one crust and crumb try.   bread_loaf_one / two / three / cake : one finished loaf, model and pictures.
#   bread_broken : the loaf broken in two.   bread_scan : a CC0 scanned loaf (ambientCG, CC0 1.0) under the same light and cameras.
import time
T0 = time.time(); F = np.float32
# size, dome, groove, burn, flour, gloss, crumb openness, seed
TRY = dict(a=dict(burn=1.0, flour=1.0, groove=1.0, gloss=1.0, open=1.0), b=dict(burn=1.35, flour=.6, groove=1.15, gloss=1.5, open=1.4),
           c=dict(burn=.75, flour=1.5, groove=.85, gloss=.7, open=.7), d=dict(burn=1.15, flour=1.0, groove=1.35, gloss=1.2, open=1.9), e=dict(burn=.95, flour=1.25, groove=1.1, gloss=1.0, open=1.25))
PICK = 'a'
LOAVES = dict(one=dict(R=.118, H=.082, seed=11, burn=1.0, crack=(-2.4, 1.7), phase=.10),
              two=dict(R=.106, H=.090, seed=23, burn=1.3, crack=(-.9, 1.2), phase=.52, flour=.7, oval=.05),
              three=dict(R=.126, H=.070, seed=37, burn=.8, crack=(-1.7, .9), phase=.31, flour=1.4, groove=.85),
              broken=dict(R=.115, H=.084, seed=53, burn=1.05, crack=(1.2, 1.3), phase=.22),
              cake=dict(R=.072, H=.030, seed=71, burn=.9, crack=(0, 0), phase=0, cake=True))

def loaf_par(name, var):
    L = dict(flour=1.0, groove=1.0, burn=1.0, gloss=1.0, open=1.0, oval=.02, cake=False); L.update(LOAVES[name])
    for k, v in TRY[var].items(): L[k] = L[k]*v
    return L

def rad(L, x, y):
    "radius and angle, the outline not quite round"
    a = np.arctan2(y, x); r = np.hypot(x, y); s = L['seed']
    w = 1+L['oval']*np.cos(2*a+s)+.022*np.cos(3*a+s*2.3)+.028*vn(np.cos(a)*2.2, np.sin(a)*2.2, a*0, s)
    return r/w, a

def lines(L, x, y):
    "distance (m) to the nearest of the eight score lines"
    r = np.hypot(x, y); a = np.arctan2(y, x)-L['phase']; s = L['seed']; best = r*0+9
    for k in range(8):
        off = .07*math.sin(s*3.1+k*2.3); da = (a-k*math.pi/4-off+math.pi) % (2*math.pi)-math.pi
        d = np.abs(da*r+.0030*vn(r*55, r*0+k*3, r*0, s+5)+.0011*vn(r*190, r*0+k*7, r*0, s+6)); best = np.minimum(best, np.where(np.abs(da) < 1.2, d, 9))
    return best

def crack_of(L, x, y, z):
    "the side split: (distance to its line, how wide there)"
    a0, span = L['crack']; r, a = rad(L, x, y); s = L['seed']; t = ((a-a0+math.pi) % (2*math.pi)-math.pi)/max(span, 1e-3)
    wide = np.clip(1-(2*t-.9)**2, 0, 1)*(1 if span else 0)
    zc = L['H']*.40+.0065*vn(a*5, a*0, a*0, s+8)+.0026*vn(a*19, a*0, a*0, s+9)
    return z-zc+.0016*vn(x*190, y*190, z*190, s+10), wide

def outer(L, X, Y, Z, fine=True):
    "the baked form without fine grain: negative inside"
    R, H = L['R'], L['H']; s = L['seed']; r, a = rad(L, X, Y); q = r/R
    zc = H*.36; g = lines(L, X, Y) if fine else q*0+.016; gw = .010 if not L['cake'] else .001
    swell = 0 if L['cake'] else (.0045*(1-np.exp(-(g/.016)**2))-.0025)*ss(.05, .35, q)          # each eighth rose by itself
    top = (H-zc)*(1+.05*vn(X*22, Y*22, X*0, s+1))+swell
    p = 2.9 if L['cake'] else 2.25
    up = (q**p+(np.clip(Z-zc, 0, None)/np.maximum(top, .004))**p)**(1/p)-1
    dn = (q**3.6+(np.clip(zc-Z, 0, None)/(zc+.002))**3.6)**(1/3.6)-1
    d = np.where(Z > zc, up*np.minimum(R, H*.9)*.75, dn*zc*1.5)
    d = np.maximum(d, q*R-R*1.04)
    return smax(d, .0015+.0012*vn(X*38, Y*38, X*0, s+2)-Z, .006)

def skin(L, x, y, z, d):
    "grain of the crust, added near the surface: score cuts, split, lumps, blisters, pits"
    s = L['seed']; cake = L['cake']
    if not cake:
        g = lines(L, x, y); r = np.hypot(x, y); topm = ss(L['H']*.30, L['H']*.52, z); G = L['groove']
        depth = .0085*G*(.75+.35*vn(x*40, y*40, x*0, s+11))*ss(.004, .016, r)
        w = .0033*(1+.35*vn(x*60, y*60, z*60, s+12))
        d = d+topm*(depth*np.exp(-(g/w)**2)+.0030*G*np.exp(-(g/.0090)**2)-.0019*np.exp(-((g-w*1.7)/.0024)**2))
        d = d-.0025*np.exp(-(r/.010)**2)*topm
        cz, wide = crack_of(L, x, y, z); rr, _ = rad(L, x, y); side = ss(.70, .86, rr/L['R'])
        h = .0052*wide*(1+.4*vn(x*70, y*70, z*70, s+13))
        d = d+side*(.0095*wide*np.exp(-(cz/(h+.0006))**4)-.0026*wide*np.exp(-((cz-h*1.7-.001)/.0040)**2))
        d = d+side*np.exp(-(cz/(h+.002))**2)*wide*.0024*fbm((x, y, z), (260, 260, 260), s+14, 2)
    else:
        a = np.arctan2(y, x); rr = np.hypot(x, y)
        for k in range(6):                   # a barley cake cracks from the rim as it dries
            da = (a-k*1.07-.4*math.sin(s+k*5)+math.pi) % (2*math.pi)-math.pi; wd = ss(L['R']*(.45+.08*(k % 3)), L['R'], rr)
            b = np.abs(da*rr+.003*vn(rr*110, rr*0+k, rr*0, s+15)); d = d+.005*wd*np.exp(-(b/(.0004+.0016*wd))**2)
        d = d+.0045*np.exp(-((x-.006)**2+(y+.004)**2)/.00022)*ss(.012, .022, z)       # the baker's thumb
        d = d-.0017*ss(.25, .75, vn(x*260, y*260, z*260, s+16))
    d = d-.0023*fbm((x, y, z), (42, 42, 42), s+17, 3)-.0008*fbm((x, y, z), (140, 140, 140), s+18, 2)
    d = d-.00075*ss(.38, .8, vn(x*210, y*210, z*210, s+19))                  # blisters
    d = d+.00060*ss(.55, .9, vn(x*420, y*420, z*420, s+20))                  # pits
    return d

def tear(L, y, z):
    "where the loaf was torn: x of the broken face"
    s = L['seed']
    return (.013*vn(y*24, z*24, y*0, s+30)+.0065*vn(y*55, z*60, y*0, s+31)+.0026*(1-2*np.abs(vn(y*150, z*95, y*0, s+32)))+.0009*vn(y*420, z*420, y*0, s+33)+.10*y*0)

def bubbles(L):
    "gas holes of the crumb, many small and few large, only near the torn face"
    r = np.random.default_rng(L['seed']+40); B = []; R, H = L['R'], L['H']
    for side in (-1, 1):
        for n, lo, hi in ((2600, .0008, .0019), (480, .0019, .0036), (int(70*L['open']), .0036, .0065), (int(13*L['open']), .0065, .0105)):
            k = 0
            while k < n//2:
                y = r.uniform(-R, R); z = r.uniform(.006, H-.006); rx = r.uniform(lo, hi)*(.75+.25*L['open'])
                zt = H*.36+(H*.64)*max(0, 1-(abs(y)/R)**2.25)**(1/2.25)
                if abs(y) > R-rx*1.3-.006 or z > zt-rx-.007 or z < rx*.8+.004: continue
                ry, rz = rx*r.uniform(.8, 1.6), rx*r.uniform(.65, 1.15); k += 1
                B.append((y, z, side*rx*r.uniform(-.25, .55), rx*r.uniform(.8, 1.2), ry, rz, r.uniform(-.7, .7), side))
    return B

def loaf_sdf(L, part=0):
    "part 0: whole. 1 / -1: the half with x below / above the torn face"
    B = bubbles(L) if part else []
    def sdf(X, Y, Z, vox):
        d = outer(L, X, Y, Z, False); near = np.abs(d) < .022; d[near] = skin(L, X[near], Y[near], Z[near], outer(L, X[near], Y[near], Z[near]))
        if not part: return d
        xs = X[:, 0, 0]; ys = Y[0, :, 0]; zs = Z[0, 0, :]
        f = np.empty(X.shape, F); f[:] = tear(L, Y[0], Z[0])[None]
        cut = (X-f)*part; nr = np.abs(cut) < .006; cut[nr] -= .0011*fbm((X[nr], Y[nr], Z[nr]), (300, 300, 300), L['seed']+34, 2)+.0012*ss(.2, .8, vn(X[nr]*90, Y[nr]*210, Z[nr]*210, L['seed']+35))
        d = smax(d, cut, .0012)
        for y, z, dx, rx, ry, rz, tw, side in B:
            if side != part: continue
            x0 = float(tear(L, np.array([y], F), np.array([z], F))[0])-part*dx
            m = max(rx, ry, rz)*1.35
            i0, i1 = np.searchsorted(xs, (x0-m, x0+m)); j0, j1 = np.searchsorted(ys, (y-m, y+m)); k0, k1 = np.searchsorted(zs, (z-m, z+m))
            if i0 == i1 or j0 == j1 or k0 == k1: continue
            S = (slice(i0, i1), slice(j0, j1), slice(k0, k1)); a, b, c = X[S]-x0, Y[S]-y, Z[S]-z
            b, c = b*math.cos(tw)+c*math.sin(tw), -b*math.sin(tw)+c*math.cos(tw)
            e = (np.sqrt((a/rx)**2+(b/ry)**2+(c/rz)**2)-1+.28*vn(X[S]*520, Y[S]*520, Z[S]*520, 77))*min(rx, ry, rz)
            d[S] = smax(d[S], -e, .0007)
        return d
    return sdf

def loaf_masks(L, part, V, N):
    "per point: score, crumb, underside, ridge, shade, depth in a hole, split"
    x, y, z = V.T; m = np.zeros((len(V), 7), F); s = L['seed']
    if not L['cake']:
        g = lines(L, x, y); top = ss(L['H']*.30, L['H']*.52, z)
        m[:, 0] = np.exp(-(g/.0045)**2)*top; m[:, 3] = np.exp(-((g-.0070)/.0036)**2)*top
        cz, wide = crack_of(L, x, y, z); rr, _ = rad(L, x, y); side = ss(.70, .86, rr/L['R']); h = .0055*wide
        m[:, 6] = side*ss(.06, .35, wide)*np.exp(-(cz/(h+.0008))**4)
        m[:, 3] = np.maximum(m[:, 3], side*wide*np.exp(-((cz-h*1.9-.001)/.0035)**2))
    m[:, 2] = ss(.007, .0025, z)*ss(-.35, -.8, N[:, 2])
    # shade: how much of the form stands just above the point
    def probe(k):
        P = V+N*F(k); d = outer(L, *P.T); near = np.abs(d) < .016; d[near] = skin(L, P[near, 0], P[near, 1], P[near, 2], d[near]); return np.clip(1-d/(k*.8), 0, 1)
    m[:, 4] = .55*probe(.004)+.45*probe(.010)
    if part:
        f = tear(L, y, z); depth = (f-x)*part; inside = ss(-.0022, -.0048, outer(L, x, y, z))
        m[:, 1] = ss(-.0022, -.0003, depth)*inside
        m[:, 5] = ss(.0012, .0065, depth)*inside; m[:, 4] *= 1-m[:, 1]
    return m

def ramp(t, stops):
    t = np.clip(t, 0, 1); xs = [a for a, _ in stops]
    return np.stack([np.interp(t, xs, [c[i] for _, c in stops]) for i in range(3)], 1).astype(F)

CRUST = ((0, (.80, .645, .40)), (.22, (.76, .55, .27)), (.42, (.68, .42, .15)), (.60, (.54, .285, .085)), (.76, (.38, .17, .052)), (.90, (.23, .095, .036)), (1, (.085, .048, .030)))

def loaf_shade(L, P, Nn, M):
    x, y, z = P; s = L['seed']; n = x.size
    groove, crumb, under, ridge, ao, depth, split = M.T
    fine = vn(x*1100, y*1100, z*1100, s+50); speck = vn(x*420, y*420, z*420, s+51); mid = fbm((x, y, z), (60, 60, 60), s+52, 3); big = fbm((x, y, z), (17, 17, 17), s+53, 4); P3 = (x, y, z)
    H = L['H']; zr = z/H
    if L['cake']:
        bake_ = .34+.30*big+.14*mid+.55*ss(.5, 1.0, np.hypot(x, y)/L['R'])*ss(-.2, .6, big+mid)
        col = ramp(bake_*L['burn'], ((0, (.70, .58, .39)), (.4, (.60, .46, .27)), (.65, (.45, .30, .15)), (.85, (.27, .16, .08)), (1, (.11, .075, .05))))
        grit = vn(x*330, y*330, z*330, s+54); col = col+(np.array((.80, .70, .49), F)-col)*(ss(.40, .68, grit)*.75)[:, None]; col = col*(1-.45*ss(.55, .8, -grit))[:, None]
        husk = ss(.72, .9, vn(x*210, y*640, z*420, s+55)); col = col+(np.array((.34, .23, .11), F)-col)*(husk*.7)[:, None]
        ro = .88+.06*fine; h = .00035*fine+.0006*ss(.4, .7, grit)
    else:
        b = (.34+.20*ss(.25, .95, zr)+.30*big+.17*mid+.07*speck+.30*ridge-.12*ss(.35, .1, zr)+.12*ss(-.15, .5, fbm(P3, (9, 9, 9), s+56, 2)))*(.55+.45*L['burn'])
        col = ramp(b, CRUST)
        blister = ss(.40, .78, vn(x*210, y*210, z*210, s+19)); col = col*(1-.30*blister*ss(.35, .7, b))[:, None]+(np.array((.80, .55, .24), F)-col*(1-.30*blister[:, None]*0))*(.30*ss(.45, .8, vn(x*330, y*330, z*330, s+57))*ss(.25, .6, b)*(1-ss(.7, .9, b)))[:, None]
        craz = ss(.86, .98, 1-np.abs(fbm(P3, (190, 190, 190), s+58, 2)))*ss(-.1, .4, fbm(P3, (30, 30, 30), s+59, 2)); col = col+(np.array((.82, .64, .36), F)-col)*(craz*.45)[:, None]
        col = col*(1+.07*fine+.05*speck)[:, None]
        ro = (.62-.12*(L['gloss']-1)+.14*mid+.08*fine); h = .00012*fine+.00020*speck-.0002*craz
        # the opened cuts and the split: pale, dry, torn dough
        pale = ramp(.16+.35*mid+.22*big+.30*ss(.55, .9, zr)*0, CRUST)
        torn = np.clip(ss(.30, .85, groove+.25*mid)+ss(.15, .6, split+.2*mid), 0, 1)
        col = col+(pale*(1+.10*vn(x*700, y*700, z*700, s+60))[:, None]-col)*(torn*.9)[:, None]; ro = ro+(.86-ro)*torn; h = h+torn*(.0005*vn(x*520, y*520, z*520, s+61))
        # flour: lies in the cuts, thin patches on the shoulders
        patch = ss(-.05, .55, fbm(P3, (21, 21, 21), s+62, 4)); grain = vn(x*820, y*820, z*820, s+63)*.6+vn(x*300, y*300, z*300, s+64)*.5
        up = ss(.3, .9, Nn[2])
        fl = np.clip(L['flour']*(groove*ss(-.5, .4, fbm(P3, (38, 38, 38), s+76, 3)+.5*grain)*(.55+.5*mid+.8*grain)+up*patch*np.clip(.20+1.2*grain, 0, 1)*.75+.9*ss(.52, .8, grain+.25*patch)*up*.7+.5*split*ss(.2, .8, grain)), 0, .95)
        col = col+(np.array((.87, .81, .68), F)*(1+.06*fine)[:, None]-col)*fl[:, None]; ro = ro+(.95-ro)*fl; h = h+.00018*fl*speck
    # flat floury floor of the loaf, with specks of ash from the oven
    base = ramp(.20+.75*ss(.0, .6, fbm(P3, (24, 24, 24), s+65, 4))+.15*mid, ((0, (.78, .65, .43)), (.5, (.65, .47, .24)), (.8, (.44, .27, .12)), (1, (.20, .12, .065))))
    dust = ss(-.1, .6, fbm(P3, (45, 45, 45), s+66, 3))*np.clip(.35+vn(x*600, y*600, z*600, s+67), 0, 1); base = base+(np.array((.85, .79, .66), F)-base)*(dust*.65)[:, None]
    ash = ss(.50, .68, vn(x*360, y*360, z*360, s+68)+.25*fbm(P3, (70, 70, 70), s+69, 2)); ash2 = ss(.64, .80, vn(x*900, y*900, z*900, s+70)); grey = ss(.6, .8, vn(x*240, y*240, z*240, s+71))
    base = base+(np.array((.10, .085, .07), F)-base)*np.clip(ash*.9+ash2*.8, 0, 1)[:, None]; base = base+(np.array((.55, .53, .49), F)-base)*(grey*.7)[:, None]
    col = col+(base-col)*under[:, None]; ro = ro+(.93-ro)*under; h = h*(1-under)+(.00025*fine+.0004*ash)*under
    # crumb
    if crumb.any():
        rim = ss(-.0085, -.0030, outer(L, x, y, z))
        cr = np.array((.845, .745, .535), F)*(1+.055*mid+.04*fine+.06*vn(x*130, y*260, z*260, s+72))[:, None]
        cr = cr+(np.array((.93, .86, .68), F)-cr)*(ss(.2, .7, vn(x*90, y*180, z*180, s+73))*.55)[:, None]
        bran = ss(.70, .88, vn(x*520, y*520, z*520, s+74)); cr = cr+(np.array((.50, .34, .17), F)-cr)*(bran*.65)[:, None]
        cr = cr+(np.array((.74, .55, .27), F)-cr)*(depth*.65)[:, None]
        cr = cr+(np.array((.58, .36, .14), F)-cr)*(rim*.75)[:, None]
        cro = .80+.08*fine-.34*depth
        col = col+(cr-col)*crumb[:, None]; ro = ro+(cro-ro)*crumb; h = h*(1-crumb)+crumb*(.00030*vn(x*640, y*640, z*640, s+75)+.00025*speck)*(1-.7*depth)
    col = col*(1-.34*np.clip(ao*(1-under), 0, 1))[:, None]
    return np.clip(col, 0, 1), h.astype(F), np.clip(ro, .25, 1).astype(F)

# ---------------------------------------------------------------- build and draw
def build_loaf(name, var, out, vox, size):
    import bpy, trough as T
    L = loaf_par(name, var); parts = (1, -1) if name == 'broken' else (0,); objs = []; total = 0; R, H = L['R'], L['H']
    T.shade = lambda p, P, Nn, M, n, kind, ax: loaf_shade(L, P, Nn, M)
    for part in parts:
        lo = (-R*1.14, -R*1.14, -.002); hi = (R*1.14, R*1.14, H+.012)
        if part == 1: hi = (.028, hi[1], hi[2])
        if part == -1: lo = (-.028, lo[1], lo[2])
        sdf = loaf_sdf(L, part); V, Q = T.nets(sdf, lo, hi, vox)
        V, Q = largest(V, Q); N = T.vnormals(V, Q); M = loaf_masks(L, part, V, N); total += len(Q)*2; log(name, part, 'triangles', len(Q)*2)
        UV, col, nm, orm = T.bake(None, [(name, 'loaf', None, V, Q, N, M)], size, name)
        tag = f'{name}{ {0: "", 1: "_a", -1: "_b"}[part]}'
        for s_, a, q in (('c', col, 93), ('n', nm, 95), ('r', orm, 90)): T.save(a, f'{out}/{tag}_{s_}.jpg', q)
        del col, nm, orm
        m = bpy.data.materials.new('M_'+tag); m.use_nodes = True; n = m.node_tree.nodes; Lk = m.node_tree.links.new; b = n['Principled BSDF']
        def img(s_, nc):
            t = n.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(f'{out}/{tag}_{s_}.jpg')
            if nc: t.image.colorspace_settings.name = 'Non-Color'
            return t
        Lk(img('c', 0).outputs[0], b.inputs['Base Color']); nn = n.new('ShaderNodeNormalMap'); Lk(img('n', 1).outputs[0], nn.inputs['Color']); Lk(nn.outputs[0], b.inputs['Normal']); sp = n.new('ShaderNodeSeparateColor'); Lk(img('r', 1).outputs[0], sp.inputs[0]); Lk(sp.outputs['Green'], b.inputs['Roughness'])
        me = bpy.data.meshes.new(tag); me.vertices.add(len(V)); me.vertices.foreach_set('co', V.astype(F).ravel()); me.loops.add(Q.size); me.polygons.add(len(Q)); me.loops.foreach_set('vertex_index', Q.astype(np.int32).ravel()); me.polygons.foreach_set('loop_start', np.arange(0, Q.size, 4, dtype=np.int32)); me.update(calc_edges=True)
        l = me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv', UV[0].astype(F).ravel()); me.materials.append(m); me.polygons.foreach_set('use_smooth', np.full(len(Q), True)); me.update(); o = bpy.data.objects.new(tag, me); bpy.context.scene.collection.objects.link(o); objs.append(o)
    log(name, 'ALL', total, 'triangles')
    return objs, total

def largest(V, Q):
    "drops crumbs of mesh that hang free inside holes"
    lab = np.arange(len(V))
    while True:
        low = lab[Q].min(1); new = lab.copy()
        for i in range(4): np.minimum.at(new, Q[:, i], low)
        new = new[new]
        if np.array_equal(new, lab): break
        lab = new
    ids, cnt = np.unique(lab[Q[:, 0]], return_counts=True); keep = lab[Q[:, 0]] == ids[cnt.argmax()]; Q = Q[keep]
    used = np.unique(Q); ren = np.zeros(len(V), np.int64); ren[used] = np.arange(len(used))
    return V[used], ren[Q].astype(np.int32)

def daylight(floor_scale=1.1, samples=96):
    import bpy
    from mathutils import Vector as Vc
    sc = bpy.context.scene; scans = os.environ.get('PROPS_SCANS', '/tmp/scans')
    bpy.ops.mesh.primitive_plane_add(size=4); fl = bpy.context.object; m = bpy.data.materials.new('board'); m.use_nodes = True; n = m.node_tree.nodes; Lk = m.node_tree.links.new; b = n['Principled BSDF']; b.inputs['Roughness'].default_value = .82; fl.data.materials.append(m)
    p = scans+'/weathered_brown_planks/diff.jpg'
    if os.path.exists(p):
        tc = n.new('ShaderNodeTexCoord'); mp = n.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (floor_scale,)*3; t = n.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(p); Lk(tc.outputs['Object'], mp.inputs[0]); Lk(mp.outputs[0], t.inputs[0]); hs = n.new('ShaderNodeHueSaturation'); hs.inputs['Saturation'].default_value = .8; hs.inputs['Value'].default_value = .85; Lk(t.outputs[0], hs.inputs['Color']); Lk(hs.outputs[0], b.inputs['Base Color'])
    else: b.inputs['Base Color'].default_value = (.20, .14, .09, 1)
    l = bpy.data.lights.new('s', 'SUN'); l.energy = 3.4; l.angle = .03; l.color = (1, .93, .82); o = bpy.data.objects.new('s', l); sc.collection.objects.link(o); o.rotation_euler = Vc((-.70, -.42, .60)).to_track_quat('Z', 'Y').to_euler()
    wo = bpy.data.worlds.new('w'); sc.world = wo; wo.use_nodes = True; g = wo.node_tree.nodes['Background']; g.inputs[0].default_value = (.55, .56, .62, 1); g.inputs[1].default_value = .65
    r = sc.render; r.engine = 'CYCLES'; sc.cycles.samples = samples; sc.cycles.use_denoising = True; sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'; r.threads_mode = 'FIXED'; r.threads = 4
    cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co; cam.clip_start = .01
    return co

def shot(co, path, az, el, target, dist, fov=46, ray=False, res=1600):
    import bpy
    from mathutils import Vector as Vc
    sc = bpy.context.scene; a, e = math.radians(az), math.radians(el); d = Vc((math.sin(a)*math.cos(e), -math.cos(a)*math.cos(e), math.sin(e))); t = Vc(target)
    if ray:
        bpy.context.view_layer.update(); ok, p, *_ = sc.ray_cast(bpy.context.evaluated_depsgraph_get(), t+d*.6, -d); t = p if ok and p.z > .004 else t
    co.location = t+d*dist; co.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); co.data.angle = math.radians(fov)
    r = sc.render; r.resolution_x = r.resolution_y = res; r.image_settings.file_format = 'JPEG'; r.image_settings.quality = 94; r.filepath = path; bpy.ops.render.render(write_still=True); log('PICTURE', os.path.basename(path))

def views(co, out, name, objs, H, res, broken=False):
    import bpy
    if not broken:
        shot(co, f'{out}/{name}_one.jpg', 25, 34, (0, 0, H*.45), 1.0, res=res)
        shot(co, f'{out}/{name}_near.jpg', -30, 38, (0, -.02, H*.6), .30, ray=True, res=res)
        o = objs[0]; o.rotation_euler = (math.radians(180), 0, 0); o.location = (0, 0, H+.006)
        shot(co, f'{out}/{name}_under.jpg', 10, 62, (0, 0, H*.9), .34, res=res)
    else:
        a, b = objs                                  # the halves turned so that both torn faces look up and forward
        a.rotation_euler = (0, 0, math.radians(-62)); a.location = (-.062, .014, 0)
        b.rotation_euler = (0, 0, math.radians(58)); b.location = (.062, .020, 0)
        shot(co, f'{out}/{name}_one.jpg', 4, 30, (0, 0, H*.45), 1.0, res=res)
        shot(co, f'{out}/{name}_pair.jpg', 4, 24, (0, 0, H*.45), .46, res=res)
        shot(co, f'{out}/{name}_near.jpg', 14, 16, (-.06, -.03, H*.5), .30, ray=True, res=res)

def scan_loaf(out):
    "a CC0 scan (ambientCG 3DBread006, CC0 1.0) brought to the size of our loaf, same light and cameras"
    import bpy, zipfile, urllib.request as u
    from mathutils import Vector as Vc
    z = '/tmp/b6.zip'; open(z, 'wb').write(u.urlopen(u.Request('https://ambientcg.com/get?file=3DBread006_HQ-2K-JPG.zip', headers={'User-Agent': 'plain-props'}), timeout=300).read())
    zipfile.ZipFile(z).extractall('/tmp/b6'); bpy.ops.wm.read_factory_settings(use_empty=True)
    try: bpy.ops.wm.usd_import(filepath='/tmp/b6/3DBread006_HQ-2K-JPG.usdc')
    except Exception as x:
        log('usd', x)
        with bpy.data.libraries.load('/tmp/b6/3DBread006_HQ-2K-JPG.blend') as (s, d): d.objects = s.objects
        [bpy.context.scene.collection.objects.link(o) for o in d.objects]
    for o in list(bpy.context.scene.objects):
        if o.type in ('LIGHT', 'CAMERA'): bpy.data.objects.remove(o)
    M = [o for o in bpy.context.scene.objects if o.type == 'MESH']; bpy.context.view_layer.update()
    P = [o.matrix_world @ Vc(c) for o in M for c in o.bound_box]; lo = Vc([min(p[i] for p in P) for i in range(3)]); hi = Vc([max(p[i] for p in P) for i in range(3)])
    size = hi-lo; k = .236/max(size.x, size.y); tris = sum(len(o.data.loop_triangles) or len(o.data.polygons) for o in M)
    root = bpy.data.objects.new('root', None); bpy.context.scene.collection.objects.link(root)
    for o in M:
        mw = o.matrix_world.copy(); o.parent = root; o.matrix_world = mw
    root.scale = (k, k, k); root.location = (-(lo.x+hi.x)/2*k, -(lo.y+hi.y)/2*k, -lo.z*k); H = size.z*k
    for o in M:
        for m in o.data.materials:
            if m and m.use_nodes: log('scan material', m.name, [n.image.name for n in m.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image])
    say = f'3DBread006 raw size {tuple(round(v, 3) for v in size)}, scaled x{k:.4f} to 23.6 cm wide, height {H*100:.1f} cm, faces {tris}, CC0 1.0 ambientCG'
    log(say); open(out+'/scan.txt', 'w').write(say+'\n'); co = daylight()
    shot(co, f'{out}/scan_one.jpg', 25, 34, (0, 0, H*.45), 1.0)
    shot(co, f'{out}/scan_near.jpg', -30, 38, (0, -.02, H*.6), .30, ray=True)

def run_bread(what, out):
    import bpy
    os.makedirs(out, exist_ok=True); w = what.split('_'); mode = w[1]
    if mode == 'scan': return scan_loaf(out)
    if mode == 'try':
        var = w[2]
        for name in ('one', 'broken'):
            bpy.ops.wm.read_factory_settings(use_empty=True); objs, _ = build_loaf(name, var, out, .0009 if name == 'one' else .00075, 2048)
            co = daylight(samples=40); H = LOAVES[name]['H']; key = f'try_{var}_{name}'
            if name == 'one':
                shot(co, f'{out}/{key}_one.jpg', 25, 34, (0, 0, H*.45), .55, res=900); shot(co, f'{out}/{key}_near.jpg', -30, 38, (0, -.02, H*.6), .30, ray=True, res=900)
            else:
                a, b = objs; a.rotation_euler = (0, 0, math.radians(-62)); a.location = (-.062, .014, 0); b.rotation_euler = (0, 0, math.radians(58)); b.location = (.062, .020, 0)
                shot(co, f'{out}/{key}_near.jpg', 14, 16, (-.06, -.03, H*.5), .30, ray=True, res=900)
    else:
        name = w[2] if mode == 'loaf' else 'broken'; bpy.ops.wm.read_factory_settings(use_empty=True)
        L = loaf_par(name, PICK); vox = .00056 if name != 'cake' else .00036
        objs, total = build_loaf(name, PICK, out, vox, 4096)
        bpy.ops.object.select_all(action='DESELECT')
        if name == 'broken':                          # in the model the halves lie apart, side by side
            objs[0].location = (-.04, 0, 0); objs[1].location = (.04, 0, 0)
        for o in objs: o.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]; g = f'{out}/bread_{name}.glb'; bpy.ops.export_scene.gltf(filepath=g, export_format='GLB', export_image_format='AUTO', use_selection=True)
        nb = os.path.getsize(g); b = open(g, 'rb').read(); os.remove(g)
        for i in range(0, len(b), 90_000_000): open(f'{g}.{i//90_000_000:02d}', 'wb').write(b[i:i+90_000_000])
        open(f'{out}/{name}.txt', 'w').write(f'triangles {total}\nglb bytes {nb}\nmaps 4096 per piece\n')
        co = daylight(); views(co, out, name, objs, L['H'], 1600, name == 'broken')
    for f in os.listdir(out):
        if f.endswith(('_c.jpg', '_n.jpg', '_r.jpg')): os.remove(os.path.join(out, f))
if __name__ == '__main__': run_bread(sys.argv[1], sys.argv[2])
