"""A round flat loaf, scored into eight parts before baking."""
import os, sys
for _d in ('tools', 'fine'): sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d))
import math, numpy as np
from trough import vn, fbm, ss, smax, smin, log, scallop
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
TRY = dict(a=dict(burn=.9, flour=1.35, groove=.95, gloss=.4, open=1.25), b=dict(burn=1.35, flour=.6, groove=1.15, gloss=1.5, open=1.4),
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
        depth = .0068*G*(.75+.35*vn(x*40, y*40, x*0, s+11))*ss(.004, .016, r)
        w = .0033*(1+.35*vn(x*60, y*60, z*60, s+12))
        d = d+topm*(depth*np.exp(-(g/w)**2)+.0024*G*np.exp(-(g/.0100)**2)-.0019*np.exp(-((g-w*1.7)/.0024)**2))
        d = d-.0025*np.exp(-(r/.010)**2)*topm
        cz, wide = crack_of(L, x, y, z); rr, _ = rad(L, x, y); side = ss(.70, .86, rr/L['R'])
        h = .0052*wide*(1+.4*vn(x*70, y*70, z*70, s+13))
        d = d+side*(.0095*wide*np.exp(-(cz/(h+.0006))**4)-.0015*wide*np.exp(-((cz-h*1.7-.001)/.0040)**2))
        d = d+side*np.exp(-(cz/(h+.002))**2)*wide*.0024*fbm((x, y, z), (260, 260, 260), s+14, 2)
    else:
        a = np.arctan2(y, x); rr = np.hypot(x, y)
        for k in range(6):                   # a barley cake cracks from the rim as it dries
            da = (a-k*1.07-.4*math.sin(s+k*5)+math.pi) % (2*math.pi)-math.pi; wd = ss(L['R']*(.45+.08*(k % 3)), L['R'], rr)
            b = np.abs(da*rr+.003*vn(rr*110, rr*0+k, rr*0, s+15)); d = d+.005*wd*np.exp(-(b/(.0004+.0016*wd))**2)
        top = ss(.012, .022, z)
        for px, py, deep in ((.004, -.006, .0048), (-.026, .016, .0034), (.027, .020, .0030), (-.012, -.032, .0026)):     # finger dents
            d = d+deep*np.exp(-((x-px)**2/.00011+(y-py)**2/.00017)**1.4)*top
        d = d-.0004*ss(.25, .75, vn(x*260, y*260, z*260, s+16))*(1-.7*top)
    k = np.where(z > L['H']*.6, .25, .6) if cake else 1
    d = d-k*(.0015*fbm((x, y, z), (42, 42, 42), s+17, 3)+.0008*fbm((x, y, z), (140, 140, 140), s+18, 2))
    d = d-k*.00075*ss(.38, .8, vn(x*210, y*210, z*210, s+19))                  # blisters
    d = d+k*.00060*ss(.55, .9, vn(x*420, y*420, z*420, s+20))                  # pits
    return d

def tear(L, y, z):
    "where the loaf was torn: x of the broken face"
    s = L['seed']
    return (.013*vn(y*24, z*24, y*0, s+30)+.0065*vn(y*55, z*60, y*0, s+31)+.0014*(1-2*np.abs(vn(y*150, z*95, y*0, s+32)))+.0009*vn(y*420, z*420, y*0, s+33)+.10*y*0)

def bubbles(L):
    "gas holes of the crumb: very different sizes, few big; flattened along the crust, small and dense under it"
    r = np.random.default_rng(L['seed']+40); B = []; R, H = L['R'], L['H']
    for side in (-1, 1):
        for n, lo, hi, deep in ((2400, .0011, .0016, 140), (460, .0017, .0025, 0), (120, .0026, .0034, 0), (30, .0034, .0042, 0), (10, .0042, .0052, 0)):
            k = 0; tries = 0
            while k < n//2 and tries < 40000:
                tries += 1; y = r.uniform(-R, R); z = r.uniform(.004, H-.004)
                zt = H*.36+(H*.64)*max(0, 1-(abs(y)/R)**2.25)**(1/2.25); near = min(zt-z, (R-abs(y))*.9, z)          # way to the crust
                if near < .0035: continue
                squeeze = min(1, max(0, (near-.004)/.016))
                rr = r.uniform(lo, hi)*(.55+.45*squeeze)
                if rr > near*.55 or (lo > .0036 and squeeze < .75): continue
                ang = math.atan2(z-H*.40, y)+math.pi/2+r.uniform(-.35, .35)*(1+2*squeeze)        # long way lies along the crust
                lng = rr*r.uniform(1.0, 1.35)*(1.35-.35*squeeze); sht = rr*r.uniform(.72, 1.0)*(.6+.4*squeeze); k += 1
                dx = rr*r.uniform(-.55, .70)
                B.append((y, z, side*dx, rr*r.uniform(.75, 1.05), lng, sht, ang, side))
                if rr > .0031:                       # a big hole is several gas cells run together: thin cusps and webs stay between them
                    for j in range(int(r.integers(2, 5))):
                        t = r.uniform(0, 2*math.pi); q = rr*r.uniform(.45, .7)
                        B.append((y+math.cos(t)*lng*.95, z+math.sin(t)*sht*.95, side*(dx+r.uniform(-.3, .4)*q), q, q*r.uniform(.95, 1.3), q*r.uniform(.75, 1.0), ang, side))
    return B

def webs(L, part):
    "thin skins left standing across the larger holes: (y, z, x offset, half length, radius, angle)"
    r = np.random.default_rng(L['seed']+41+part); W = []
    for y, z, dx, rx, ry, rz, tw, side in bubbles(L):
        if side != part or ry < .0045: continue
        for j in range(int(r.integers(1, 3))):
            W.append((y+r.uniform(-.3, .3)*ry, z+r.uniform(-.3, .3)*rz, dx*.5, ry*1.15, r.uniform(.00045, .00065), tw+math.pi/2+r.uniform(-.7, .7)))
    return W

def loaf_sdf(L, part=0):
    "part 0: whole. 1 / -1: the half with x below / above the torn face"
    B = bubbles(L) if part else []; W = webs(L, part) if part else []
    def sdf(X, Y, Z, vox):
        d = outer(L, X, Y, Z, False); near = np.abs(d) < .022; d[near] = skin(L, X[near], Y[near], Z[near], outer(L, X[near], Y[near], Z[near]))
        if not part: return d
        xs = X[:, 0, 0]; ys = Y[0, :, 0]; zs = Z[0, 0, :]
        f = np.empty(X.shape, F); f[:] = tear(L, Y[0], Z[0])[None]
        cut = (X-f)*part; nr = np.abs(cut) < .006; cut[nr] -= .0006*fbm((X[nr], Y[nr], Z[nr]), (300, 300, 300), L['seed']+34, 2)+.0008*ss(.2, .8, vn(X[nr]*90, Y[nr]*210, Z[nr]*210, L['seed']+35))
        cut[nr] -= .0011*ss(.35, .85, vn(X[nr]*240, Y[nr]*620, Z[nr]*330, L['seed']+36))         # small pulled tufts
        d = smax(d, cut, .0012); whole = d.copy()
        def window(y, z, x0, m):
            i0, i1 = np.searchsorted(xs, (x0-m, x0+m)); j0, j1 = np.searchsorted(ys, (y-m, y+m)); k0, k1 = np.searchsorted(zs, (z-m, z+m))
            return None if i0 == i1 or j0 == j1 or k0 == k1 else (slice(i0, i1), slice(j0, j1), slice(k0, k1))
        def face(y, z): return float(tear(L, np.array([y], F), np.array([z], F))[0])
        for y, z, dx, rx, ry, rz, tw, side in B:
            if side != part: continue
            x0 = face(y, z)-part*dx; S = window(y, z, x0, max(rx, ry, rz)*1.35)
            if S is None: continue
            a, b, c = X[S]-x0, Y[S]-y, Z[S]-z
            b, c = b*math.cos(tw)+c*math.sin(tw), -b*math.sin(tw)+c*math.cos(tw)
            e = (np.sqrt((a/rx)**2+(b/ry)**2+(c/rz)**2)-1)*min(rx, ry, rz)
            d[S] = smax(d[S], -e, .0006)
        for y, z, dx, half, rad_, tw in W:
            x0 = face(y, z)-part*dx; S = window(y, z, x0, half+.002)
            if S is None: continue
            a, b, c = X[S]-x0, Y[S]-y, Z[S]-z
            b, c = b*math.cos(tw)+c*math.sin(tw), -b*math.sin(tw)+c*math.cos(tw)
            t = np.clip(b, -half, half); e = np.sqrt((a-.0004*np.sin(b*900))**2+(b-t)**2+(c-.15*b*b/half)**2)-rad_*(.75+.5*(np.abs(t)/half)**2)
            d[S] = np.minimum(d[S], np.maximum(e, whole[S]))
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

CRUST = ((0, (.82, .69, .47)), (.22, (.76, .59, .35)), (.42, (.68, .47, .23)), (.60, (.54, .33, .14)), (.76, (.39, .21, .09)), (.90, (.23, .095, .036)), (1, (.085, .048, .030)))

def loaf_shade(L, P, Nn, M):
    x, y, z = P; s = L['seed']; n = x.size
    groove, crumb, under, ridge, ao, depth, split = M.T
    fine = vn(x*1100, y*1100, z*1100, s+50); speck = vn(x*420, y*420, z*420, s+51); mid = fbm((x, y, z), (60, 60, 60), s+52, 3); big = fbm((x, y, z), (17, 17, 17), s+53, 4); P3 = (x, y, z)
    H = L['H']; zr = z/H
    if L['cake']:
        bake_ = .34+.30*big+.14*mid+.55*ss(.5, 1.0, np.hypot(x, y)/L['R'])*ss(-.2, .6, big+mid)
        col = ramp(bake_*L['burn'], ((0, (.70, .58, .39)), (.4, (.60, .46, .27)), (.65, (.45, .30, .15)), (.85, (.27, .16, .08)), (1, (.11, .075, .05))))
        grit = vn(x*330, y*330, z*330, s+54); col = col+(np.array((.80, .70, .49), F)-col)*(ss(.45, .80, grit)*.35)[:, None]; col = col*(1-.16*ss(.55, .85, -grit))[:, None]
        husk = ss(.72, .9, vn(x*210, y*640, z*420, s+55)); col = col+(np.array((.34, .23, .11), F)-col)*(husk*.4)[:, None]
        ro = .88+.06*fine; h = .00014*fine+.00016*ss(.4, .7, grit); ro = ro-.08*ss(.3, .8, mid)
    else:
        b = (.34+.20*ss(.25, .95, zr)+.30*big+.17*mid+.07*speck+.22*ridge-.12*ss(.35, .1, zr)+.12*ss(-.15, .5, fbm(P3, (9, 9, 9), s+56, 2)))*(.55+.45*L['burn'])
        col = ramp(b, CRUST)
        blister = ss(.40, .78, vn(x*210, y*210, z*210, s+19)); col = col*(1-.30*blister*ss(.35, .7, b))[:, None]+(np.array((.80, .55, .24), F)-col*(1-.30*blister[:, None]*0))*(.30*ss(.45, .8, vn(x*330, y*330, z*330, s+57))*ss(.25, .6, b)*(1-ss(.7, .9, b)))[:, None]
        craz = ss(.86, .98, 1-np.abs(fbm(P3, (190, 190, 190), s+58, 2)))*ss(-.1, .4, fbm(P3, (30, 30, 30), s+59, 2)); col = col+(np.array((.82, .64, .36), F)-col)*(craz*.45)[:, None]
        col = col*(1+.07*fine+.05*speck)[:, None]
        ro = (.70-.10*(L['gloss']-1)+.14*mid+.08*fine); h = .00012*fine+.00020*speck-.0002*craz
        # the opened cuts and the split: pale, dry, torn dough
        pale = ramp(.16+.35*mid+.22*big+.30*ss(.55, .9, zr)*0, CRUST)
        torn = np.clip(ss(.30, .85, groove+.25*mid)+ss(.15, .6, split+.2*mid), 0, 1)
        col = col+(pale*(1+.10*vn(x*700, y*700, z*700, s+60))[:, None]-col)*(torn*.9)[:, None]; ro = ro+(.86-ro)*torn; h = h+torn*(.0005*vn(x*520, y*520, z*520, s+61))
        # flour: lies in the cuts, thin patches on the shoulders
        patch = ss(-.05, .55, fbm(P3, (21, 21, 21), s+62, 4)); grain = vn(x*820, y*820, z*820, s+63)*.6+vn(x*300, y*300, z*300, s+64)*.5
        up = ss(.3, .9, Nn[2])
        fl = np.clip(L['flour']*(groove*ss(-.5, .4, fbm(P3, (38, 38, 38), s+76, 3)+.5*grain)*(.55+.5*mid+.8*grain)+up*patch*np.clip(.38+1.1*grain, 0, 1)*.80+up*.10+.9*ss(.52, .8, grain+.25*patch)*up*.7+.5*split*ss(.2, .8, grain)), 0, .95)
        col = col+(np.array((.87, .81, .68), F)*(1+.06*fine)[:, None]-col)*fl[:, None]; ro = ro+(.95-ro)*fl; h = h+.00018*fl*speck
    # flat floury floor of the loaf, with specks of ash from the oven
    base = ramp(.20+.75*ss(.0, .6, fbm(P3, (24, 24, 24), s+65, 4))+.15*mid, ((0, (.78, .65, .43)), (.5, (.65, .47, .24)), (.8, (.44, .27, .12)), (1, (.20, .12, .065))))
    dust = ss(-.1, .6, fbm(P3, (45, 45, 45), s+66, 3))*np.clip(.35+vn(x*600, y*600, z*600, s+67), 0, 1); base = base+(np.array((.85, .79, .66), F)-base)*(dust*.65)[:, None]
    smear = ss(.10, .75, fbm((x+.004*mid, y, z), (38, 55, 38), s+68, 4))*ss(-.4, .5, fbm(P3, (140, 140, 140), s+69, 2))
    base = base+(np.array((.52, .48, .42), F)-base)*(smear*.65)[:, None]
    ash = ss(.80, .97, scallop(P3, (260, 260, 260), s+70))*ss(.25, .55, vn(x*55, y*55, z*55, s+71))
    base = base+(np.array((.24, .20, .16), F)-base)*(ash*.8)[:, None]
    col = col+(base-col)*under[:, None]; ro = ro+(.93-ro)*under; h = h*(1-under)+(.00025*fine+.00015*smear)*under
    # crumb
    if crumb.any():
        rim = ss(-.0050, -.0022, outer(L, x, y, z))
        pore = scallop(P3, (620, 620, 620), s+72)*(.55+.45*ss(-.3, .5, mid)); tiny = scallop(P3, (1300, 1300, 1300), s+73)
        cr = np.array((.875, .795, .610), F)*(1+.025*mid+.02*fine)[:, None]
        cr = cr+(np.array((.93, .875, .725), F)-cr)*(ss(.1, .7, vn(x*110, y*230, z*230, s+73))*.5)[:, None]
        cr = cr+(np.array((.915, .850, .680), F)-cr)*(depth*.6)[:, None]                  # light goes through soft bread: holes stay pale
        cr = cr*(1-.07*ss(.35, .85, pore)*(1-depth))[:, None]
        bran = ss(.86, .96, vn(x*520, y*520, z*520, s+74)); cr = cr+(np.array((.62, .45, .26), F)-cr)*(bran*.45)[:, None]
        cr = cr+(np.array((.70, .50, .24), F)-cr)*(rim*.8)[:, None]
        gloss = ss(.15, .7, depth)
        cro = (.66+.08*fine)*(1-gloss)+(.34+.06*fine+.08*mid)*gloss
        col = col+(cr-col)*crumb[:, None]; ro = ro+(cro-ro)*crumb
        hc = -(.00042*ss(.25, .9, pore)+.00016*ss(.4, .9, tiny))*(1-gloss)+.00010*vn(x*300, y*900, z*420, s+75)
        h = h*(1-crumb)+crumb*hc
    col = col*(1-.26*np.clip(ao*(1-under), 0, 1))[:, None]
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
        sdf = loaf_sdf(L, part); v = vox
        while True:
            V, Q = T.nets(sdf, lo, hi, v); V, Q = largest(V, Q); log(name, part, 'voxel', round(v*1000, 3), 'mm,', len(Q)*2, 'triangles')
            if name != 'broken' or len(Q)*2 <= 740000: break
            v *= 1.05
        N = T.vnormals(V, Q); M = loaf_masks(L, part, V, N); total += len(Q)*2; log(name, part, 'triangles', len(Q)*2)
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
        a.rotation_euler = (0, 0, math.radians(-92)); a.location = (-.125, 0, 0)
        b.rotation_euler = (0, 0, math.radians(62)); b.location = (.120, .02, 0)
        shot(co, f'{out}/{name}_one.jpg', 4, 30, (0, 0, H*.45), 1.0, res=res)
        shot(co, f'{out}/{name}_pair.jpg', 0, 30, (0, 0, H*.4), .64, res=res)
        shot(co, f'{out}/{name}_near.jpg', 8, 20, (-.125, -.02, H*.5), .30, res=res)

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
    if mode == 'oven': return run_oven(what, out)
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
        L = loaf_par(name, PICK); vox = .00036 if name == 'cake' else .00064 if name == 'broken' else .00056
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
# ==================== the baker's domed clay oven ====================
# pieces bread_oven_try_a .. e : one clay surface each.  bread_oven_glb : the model.  bread_oven_pic_far / mid / mouth / clay : one picture each.
# front is -y, ground z 0. clay dome 1.4 m wide, 1.08 m high, on a base of stone and mud brick with a wood store.
CY, Z0, RD, HD, WALL = .03, .58, .70, 1.08, .095
MW, MS = .25, .17                                  # arched mouth: half width, upright part
OV = dict(a=dict(stroke=1.2, crack=1.3, straw=1.8, warm=.2, cell=.19),
          b=dict(stroke=1.8, crack=.7, straw=.7, warm=.5, cell=.24),
          c=dict(stroke=.5, crack=1.5, straw=1.5, warm=-.4, cell=.15),
          d=dict(stroke=1.3, crack=1.2, straw=1.3, warm=.2, cell=.28),
          e=dict(stroke=.8, crack=.9, straw=1.8, warm=.8, cell=.21))
OV_PICK = 'a'
G = OV[OV_PICK]

def cells(x, y, z, s):
    "nearest and second nearest jittered point (cell 1): distances and a random value of the nearest"
    i, j, k = (np.floor(q).astype(np.int64) for q in (x, y, z)); f1 = np.full(x.shape, 9., F); f2 = f1.copy(); who = np.zeros(x.shape, F)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                I, J, K = i+a, j+b, k+c; d = (x-I-T.hsh(I, J, K, s))**2+(y-J-T.hsh(I, J, K, s+1))**2+(z-K-T.hsh(I, J, K, s+2))**2
                near = d < f1; f2 = np.where(near, f1, np.minimum(f2, d)); who = np.where(near, T.hsh(I, J, K, s+3), who); f1 = np.where(near, d, f1)
    return np.sqrt(f1), np.sqrt(f2), who

def arch(x, z, grow=0.0):
    "distance to the mouth outline in the front plane, negative inside"
    zc = Z0+MS; r = np.where(z > zc, np.hypot(x, z-zc), np.abs(x))
    return np.maximum(r-(MW+grow), Z0+.012-z)

def dome_q(x, y, z, t, R, H):
    q = np.hypot(x, y-CY)/R; u = np.clip(z-Z0, 0, None)/H
    return ((q**2.3+u**2.05)**(1/2.15)-1)*(R+t)

def cracks(x, y, z):
    "0..1 on the hairline net, and how far along a crack the point lies"
    c = G['cell']; w = .018
    f1, f2, _ = cells((x+w*vn(x*11, y*11, z*11, 301)+.006*vn(x*45, y*45, z*45, 302))/c, (y+w*vn(x*11, y*11, z*11, 303)+.006*vn(x*45, y*45, z*45, 304))/c, (z+w*vn(x*11, y*11, z*11, 305)+.006*vn(x*45, y*45, z*45, 306))/c, 310)
    edge = (f2-f1)*c; show = ss(-.05, .35/G['crack']-.1, fbm((x, y, z), (4.2, 4.2, 4.2), 311, 2))
    return edge, show

def strokes(x, y, z):
    "finger strokes in the wet plaster: -1 bottom of a stroke .. 0"
    th = np.arctan2(x, -(y-CY)); u = th*.62
    f1, f2, who = cells(x/.17, y/.17, z/.17, 320)
    a = (who-.5)*2.4+.3
    s = u*np.cos(a)+(z-Z0)*np.sin(a)+.009*vn(x*14, y*14, z*14, 321)
    g = np.abs(np.sin(s*math.pi/.026))
    return -(1-g**.55)*ss(.02, .22, f2-f1)*ss(-.25, .35, fbm((x, y, z), (6, 6, 6), 322, 2))

PATCH = ((.47, -.30, 1.08, .17), (-.58, .02, .86, .15), (-.20, -.45, 1.42, .11))
def patches(x, y, z):
    "0..1 on a repair, and the rim of it"
    m = x*0; rim = x*0
    for i, (px, py, pz, pr) in enumerate(PATCH):
        d = np.sqrt((x-px)**2+(y-py)**2*.5+(z-pz)**2*1.3)/pr+.28*fbm((x, y, z), (13, 13, 13), 330+i, 3)
        m = np.maximum(m, ss(1.04, .94, d)); rim = np.maximum(rim, np.exp(-((d-1.0)/.055)**2))
    return m, rim

def o_dome(X, Y, Z, vox):
    d = dome_q(X, Y, Z, 0, RD, HD); inner = dome_q(X, Y, Z, 0, RD-WALL, HD-WALL)
    near = (np.abs(d) < .035) | (np.abs(inner) < .022) | ((Y < -.45) & (Z < Z0+.62))
    x, y, z = X[near], Y[near], Z[near]; o = d[near]+.013*fbm((x, y, z), (3.2, 3.2, 3.2), 340, 3)+.0045*fbm((x, y, z), (17, 17, 17), 341, 2)
    i = inner[near]+.008*fbm((x, y, z), (6, 6, 6), 342, 3)
    # frame of clay around the mouth
    a = arch(x, z); ring = np.maximum(np.maximum(a-.085, -(y+.745+.012*vn(x*13, y*0, z*13, 343))), y+.52)
    ring = ring-.006*fbm((x, y, z), (15, 15, 15), 344, 2)
    o = T.smin(o, T.smax(ring, Z0-.02-z, .01), .035)
    pm, pr = patches(x, y, z); o = o-.007*pm-.002*pr*pm
    o = o-.0024*G['stroke']*strokes(x, y, z)*(1-pm)
    edge, show = cracks(x, y, z); o = o+.0045*show*ss(.0042, .0006, edge)*(1-pm*.8)
    m = T.smax(o, -i, .012)
    hole = T.smax(arch(x, z)+.004*vn(x*30, y*30, z*30, 345), y+.30, .01)
    m = T.smax(m, -hole, .014)
    vent = np.maximum(np.hypot(x-.02, y-.27)-.045, Z0+.75-z); m = T.smax(m, -vent, .012)
    d[near] = m; far = ~near; d[far] = np.maximum(d[far], -inner[far])
    return np.maximum(d, Z0-.012-Z)

NICHE = (.40, -.18, .40)
def stones():
    r = np.random.default_rng(5); S = []
    for side in ('front', 'back', 'left', 'right'):
        p = -.82
        while p < .80:
            w = r.uniform(.17, .34); h = r.uniform(.17, .22); c = p+w/2; p += w
            if side == 'front' and abs(c) < NICHE[0]+w/2-.06: continue
            cx, cy = (c, -.70) if side == 'front' else (c, .68) if side == 'back' else (-.72, c) if side == 'left' else (.72, c)
            hx, hy = (w/2-.006, .105) if side in ('front', 'back') else (.105, w/2-.006)
            S.append((cx, cy, h/2-.01, hx, hy, h/2, r.uniform(.03, .055), int(r.integers(999))))
    return S
STONES = stones()

def o_base(X, Y, Z, vox):
    core = T.box(X, Y, Z, (0, -.01, .30), (.775, .745, .26), .04)
    d = core+.012
    # mud bricks: courses with sunk joints, half plastered over
    course = np.floor((Z-.20)/.108); jz = np.abs(((Z-.20)/.108) % 1-.5)*.108
    along = np.where(np.abs(Y+.01) > np.abs(X)*.97, X, Y); jx = np.abs(((along+.17*(course % 2)+.012*vn(X*5, Y*5, Z*5, 350))/.34) % 1-.5)*.34
    near = np.abs(core) < .05
    x, y, z = X[near], Y[near], Z[near]
    joint = np.maximum(ss(.044, .054, jz[near]), ss(.162, .170, jx[near]))
    plaster = ss(-.08, .12, fbm((x, y, z), (2.6, 2.6, 4), 351, 3)+.35*ss(.40, .52, z))
    dn = core[near]+.012*joint*(1-plaster)-.007*plaster+.007*fbm((x, y, z), (12, 12, 12), 352, 3)+.0025*fbm((x, y, z), (55, 55, 55), 353, 2)
    for cx, cy, cz, hx, hy, hz, rr, s in STONES:
        dn = np.minimum(dn, T.box(x, y, z, (cx, cy, cz), (hx, hy, hz), rr)+.022*fbm((x, y, z), (9, 9, 9), s, 3)+.004*fbm((x, y, z), (40, 40, 40), s+1, 2))
    d[near] = dn
    # the ledge of clay on top, reaching out before the mouth
    ledge = T.box(X, Y, Z, (0, -.08, .555), (.81, .82, .033), .028)
    nl = np.abs(ledge) < .03; ledge[nl] += .006*fbm((X[nl], Y[nl], Z[nl]), (10, 10, 10), 354, 3)
    d = T.smin(d, ledge, .02)
    niche = T.box(X, Y, Z, (0, -.70, .16), (NICHE[0], .52, .24), .05)
    nn = np.abs(niche) < .03; niche[nn] += .012*fbm((X[nn], Y[nn], Z[nn]), (9, 9, 9), 355, 3)
    return T.smax(d, -niche, .012)

def logs():
    r = np.random.default_rng(9); L = []
    for row, (z, n) in enumerate(((.060, 6), (.160, 5), (.250, 4))):
        for i in range(n):
            x = (i-(n-1)/2)*.125+r.uniform(-.015, .015); rad = r.uniform(.044, .060); y0 = -.74+r.uniform(-.07, .06)
            L.append(((x, y0, z+r.uniform(-.008, .008)), (x+r.uniform(-.05, .05), y0+r.uniform(.44, .54), z+r.uniform(-.008, .01)), rad, int(r.integers(3, 7))))
    return L
LOGS = logs()
def o_logs(X, Y, Z, vox):
    d = np.full(X.shape, .2, F)
    for i, (a, b, rad, side) in enumerate(LOGS):
        near = T.box(X, Y, Z, ((a[0]+b[0])/2, (a[1]+b[1])/2, a[2]), (.10, .30, .08), 0) < .01
        if not near.any(): continue
        x, y, z = X[near], Y[near], Z[near]
        e = T.stick(x, y, z, a, b, rad, rad*.9, side, i)+.006*fbm((x, y, z), (60, 9, 60), 360+i, 2)
        d[near] = np.minimum(d[near], e)
    return d

def ashz(x, y):
    return Z0+.022+.030*np.exp(-((x/.30)**2+((y+.08)/.26)**2))+.012*fbm((x, y, x*0), (11, 11, 1), 370, 3)+.009*fbm((x, y, x*0), (48, 48, 1), 371, 3)
def o_ash(X, Y, Z, vox):
    r = np.hypot(X, Y-CY)+.04*vn(X*9, Y*9, X*0, 372)
    spill = np.maximum(np.maximum(np.abs(X)-.11-.09*vn(X*17, Y*17, X*0, 373), -.66-.07*vn(X*31, Y*31, X*0, 374)-Y), Y+.45)
    return np.maximum(np.maximum(Z-ashz(X, Y), Z0-.01-Z), np.minimum(r-.56, spill))

def embers():
    r = np.random.default_rng(13); E = []
    for i in range(110):
        x = r.normal(0, .12); y = r.normal(-.17, .11)
        s = r.uniform(.011, .030); z = float(ashz(np.array([x], F), np.array([y], F))[0])+s*.35
        E.append((x, y, z, s, s*r.uniform(.6, 1.1), s*r.uniform(.45, .8), r.uniform(0, 3.14), i))
    return E
EMB = embers()
CHAR = (((-.34, .06, .645), (.06, -.22, .665), .036), ((.36, .02, .645), (.03, -.10, .685), .030), ((-.12, .22, .66), (.22, -.16, .70), .026))
def o_ember(X, Y, Z, vox):
    d = np.full(X.shape, .2, F)
    for x, y, z, a, b, c, t, i in EMB:
        near = (np.abs(X-x) < .045) & (np.abs(Y-y) < .045) & (np.abs(Z-z) < .035)
        if not near.any(): continue
        u, v, w = X[near]-x, Y[near]-y, Z[near]-z; u, v = u*math.cos(t)+v*math.sin(t), -u*math.sin(t)+v*math.cos(t)
        e = (np.sqrt((u/a)**2+(v/b)**2+(w/c)**2)-1)*c+.005*vn(X[near]*120, Y[near]*120, Z[near]*120, 380+i)
        d[near] = np.minimum(d[near], e)
    for a, b, rad in CHAR:
        e = T.stick(X, Y, Z, a, b, rad, rad*.75, 7, 3)
        near = e < .02; e[near] += .007*(1-np.abs(vn(X[near]*55, Y[near]*55, Z[near]*55, 381)))
        d = np.minimum(d, e)
    return d

def door_frame(X, Y, Z):
    "coordinates of the leaning door slab: across, out of its face, up it"
    t = math.radians(15); px, py, pz = X-.70, Y+.99, Z
    return px, py*math.cos(t)-pz*math.sin(t), py*math.sin(t)+pz*math.cos(t)
def o_door(X, Y, Z, vox):
    u, v, w = door_frame(X, Y, Z)
    r = np.where(w > .21, np.hypot(u, w-.21), np.abs(u))
    face = T.smax(r-.272, .012-w, .012)+.004*vn(u*14, v*0, w*14, 390)
    d = T.smax(face, np.abs(v)-.027-.003*fbm((u, v, w), (14, 14, 14), 391, 2), .016)
    grip = np.sqrt((np.clip(np.abs(u)-.075, 0, None))**2+(v+.062)**2+(w-.27)**2)-.020
    for s in (-1, 1): grip = np.minimum(grip, np.sqrt((u-s*.075)**2+(np.clip(np.abs(v+.044)-.02, 0, None))**2+(w-.27)**2)-.022)
    d = T.smin(d, grip+.002*vn(u*70, v*70, w*70, 392), .014)
    edge, show = cracks(u+3, v, w); near = np.abs(d) < .015
    d[near] += (.0035*show*ss(.004, .0006, edge)-.0012*G['stroke']*strokes(u[near], v[near]-.7, w[near]+Z0))[near] if False else .0035*(show*ss(.004, .0006, edge))[near]
    return d

PA, PB = np.array((-1.16, -1.12, .012), F), np.array((-.44, -.31, 1.34), F)
def peel_frame(X, Y, Z):
    a = (PB-PA)/np.linalg.norm(PB-PA); e = np.cross(a, (0, 0, 1)); e /= np.linalg.norm(e); n = np.cross(e, a)
    px, py, pz = X-PA[0], Y-PA[1], Z-PA[2]
    return px*a[0]+py*a[1]+pz*a[2], px*e[0]+py*e[1]+pz*e[2], px*n[0]+py*n[1]+pz*n[2]
def o_peel(X, Y, Z, vox):
    t, u, v = peel_frame(X, Y, Z); Ln = float(np.linalg.norm(PB-PA))
    rad = .017+.0015*vn(t*9, u*40, v*40, 400)
    handle = np.maximum(np.hypot(u, v)-rad, np.maximum(-t, t-(Ln-.30)))
    wid = .045+.105*ss(Ln-.40, Ln-.27, t)
    blade = T.box(t, u/np.maximum(wid, .01)*.15, v, (Ln-.18, 0, 0), (.21, .15, .010-.006*0), .006)
    blade = blade+.004*ss(Ln-.08, Ln+.03, t)
    return T.smin(handle, blade, .012)+.0009*vn(t*15, u*220, v*220, 401)

# ---------------------------------------------------------------- colour
def mix(col, c, k): return col+(np.asarray(c, F)-col)*np.clip(k, 0, 1)[:, None]

def straw(x, y, z, s, cell):
    "short stalks lying every way in the clay: 0..1, and their tone"
    X, Y, Z = x/cell, y/cell, z/cell; i, j, k = (np.floor(q).astype(np.int64) for q in (X, Y, Z)); best = x*0; tone = x*0
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                I, J, K = i+a, j+b, k+c; h = [T.hsh(I, J, K, s+n) for n in range(6)]
                dx, dy, dz = X-I-h[0], Y-J-h[1], Z-K-h[2]; ux, uy, uz = h[3]-.5, h[4]-.5, h[5]-.5
                n = np.sqrt(ux*ux+uy*uy+uz*uz)+1e-6; ux, uy, uz = ux/n, uy/n, uz/n
                t = np.clip(dx*ux+dy*uy+dz*uz, -.55, .55); d = np.sqrt((dx-t*ux)**2+(dy-t*uy)**2+(dz-t*uz)**2)
                m = ss(.125, .065, d*(1+.5*np.abs(t)))*(h[3] > .35)
                tone = np.where(m > best, h[4], tone); best = np.maximum(best, m)
    return best, tone

def clay(x, y, z, Nn, new):
    "hand-plastered clay with straw: colour, height, roughness"
    P = (x, y, z); big = fbm(P, (2.4, 2.4, 2.4), 410, 4); mid = fbm(P, (11, 11, 11), 411, 3); fine = vn(x*700, y*700, z*700, 412); grit = vn(x*260, y*260, z*260, 413)
    col = np.array((.56+.035*G['warm'], .415, .275-.025*G['warm']), F)*(1+.16*big+.09*mid+.06*fine)[:, None]
    col = mix(col, (.66, .53, .37), ss(0, .55, fbm(P, (4.5, 4.5, 7), 414, 3))*.75)
    col = mix(col, (.40, .29, .19), ss(.1, .6, fbm(P, (7, 7, 3), 415, 3))*.5)
    col = mix(col, (.30, .22, .15), ss(.55, .85, grit)*.55); col = mix(col, (.72, .65, .52), ss(.70, .92, vn(x*190, y*190, z*190, 416))*.6)
    st, tone = straw(x, y, z, 420, .020)
    st = st*np.clip(G['straw']*ss(-.6, .3, mid), 0, 1)
    col = mix(col, np.where(tone[:, None] > .35, np.array((.76, .62, .34), F), np.array((.30, .21, .11), F)), st*.9)
    h = .00035*grit+.00016*fine+.0013*mid*(1-new*.6)-.0005*st+.0002*ss(.4, .7, vn(x*90, y*90, z*90, 417))
    return col, h, .92+.05*fine-.06*st

def sooting(x, y, z):
    "the fan of soot above the mouth"
    zt = Z0+MS+MW; up = z-zt
    wide = .19+.42*np.clip(up, 0, None)+.06*fbm((x, y, z), (9, 9, 4), 430, 3)
    fan = ss(1.15, .35, np.abs(x)/np.maximum(wide, .05))*ss(-.14, .01, up)*ss(.62, .10, up+.10*fbm((x, y, z), (7, 7, 7), 431, 3))
    streak = .72+.55*fbm((x, y, z), (34, 34, 5), 432, 3)
    return np.clip(fan*streak, 0, 1)*ss(-.22, -.46, y)

def o_shade(p, P, Nn, M, name, kind, ax):
    x, y, z = P; ao = M[:, 4]; P3 = (x, y, z); n = x.size
    mid = fbm(P3, (13, 13, 13), 440, 3); fine = vn(x*800, y*800, z*800, 441); blot = fbm(P3, (28, 28, 28), 442, 3)
    if kind == 'dome':
        inside = ss(.028, .008, dome_q(x, y, z, 0, RD-WALL, HD-WALL))
        pm, pr = patches(x, y, z)
        col, h, ro = clay(x, y, z, Nn, pm)
        col = mix(col, col*np.array((1.16, 1.15, 1.12), F), pm*.9); col = mix(col, (.34, .25, .17), pr*.5)
        st = strokes(x, y, z)*(1-pm); col = col*(1+.13*st*G['stroke']*.6)[:, None]; h = h+.0016*G['stroke']*st
        edge, show = cracks(x, y, z); hair = show*ss(.0019+.0008*mid, .0002, edge)*(1-pm*.75)
        f1, f2, _ = cells((x+.006*vn(x*40, y*40, z*40, 443))/.055, y/.055, (z+.006*vn(x*40, y*40, z*40, 444))/.055, 445)
        craze = ss(.0009, .0001, (f2-f1)*.055)*ss(.05, .45, fbm(P3, (6, 6, 6), 446, 2))*.6*G['crack']
        col = mix(col, (.16, .11, .075), np.maximum(hair*.85, craze*.55)); h = h-.0011*hair-.0004*craze
        # burnt orange clay round the mouth, then old smoke
        a = arch(x, z)+.035*blot+.02*mid; front = ss(-.30, -.52, y)
        burnt = ss(.19, .04, a)*front; col = mix(col, col*np.array((1.10, .83, .68), F), burnt*(.75+.25*ss(-.3, .4, mid)))
        col = mix(col, (.55, .40, .32), ss(.10, .0, a)*front*ss(.15, .6, blot)*.7)
        soot = sooting(x, y, z); lip = ss(.05, .0, arch(x, z))*front*(.35+.5*ss(-.2, .4, blot))*ss(Z0+.10, Z0+.34, z)
        vent = ss(.13, .05, np.hypot(x-.02, y-.27)+.03*mid)*ss(Z0+.7, Z0+.9, z)
        s = np.clip(soot*1.1+lip+vent*.9, 0, .96)
        col = mix(col, (.045, .038, .032), s); col = mix(col, (.17, .12, .085), ss(0, .5, s)*ss(.9, .35, s)*.35); ro = ro-.22*s
        ins = np.array((.14, .10, .07), F)*(1+.5*blot+.2*fine)[:, None]
        ins = mix(ins, (.30, .17, .10), ss(.12, .55, fbm(P3, (5, 5, 5), 447, 3))*ss(Z0+.5, Z0+.15, z))
        col = col+(ins-col)*inside[:, None]
        col = mix(col, (.30, .22, .15), ss(Z0+.10, Z0, z)*(1-inside)*.5)
    elif kind == 'base':
        col, h, ro = clay(x, y, z, Nn, x*0)
        stone = x*0
        for cx, cy, cz, hx, hy, hz, rr, s in STONES: stone = np.maximum(stone, ss(.022, .006, T.box(x, y, z, (cx, cy, cz), (hx, hy, hz), rr)))
        stone = stone*ss(.245, .20, z)
        core = T.box(x, y, z, (0, -.01, .30), (.775, .745, .26), .04)
        plaster = np.maximum(ss(-.08, .12, fbm((x, y, z), (2.6, 2.6, 4), 351, 3)+.35*ss(.40, .52, z)), ss(.51, .53, z))
        brick = (1-plaster)*(1-stone)
        bc = np.array((.47, .31, .19), F)*(1+.22*vn(np.floor((z-.2)/.108)*3.1, np.floor((x+y)/.34)*2.7, x*0, 450)+.10*mid+.08*fine)[:, None]
        joint = np.maximum(ss(.044, .054, np.abs(((z-.20)/.108) % 1-.5)*.108), ss(.162, .170, np.abs(((np.where(np.abs(y+.01) > np.abs(x)*.97, x, y)+.17*(np.floor((z-.2)/.108) % 2))/.34) % 1-.5)*.34)); bc = mix(bc, (.62, .52, .38), joint)
        col = col+(bc-col)*brick[:, None]
        sc = np.array((.55, .52, .45), F)*(1+.18*mid+.12*blot+.07*fine)[:, None]
        sc = mix(sc, (.36, .33, .29), ss(.15, .6, fbm(P3, (17, 17, 17), 451, 4))); sc = mix(sc, (.68, .65, .56), ss(.55, .85, vn(x*160, y*160, z*160, 452))*.6)
        sc = mix(sc, (.47, .38, .24), ss(.2, .6, fbm(P3, (6, 6, 6), 453, 3))*.6)
        col = col+(sc-col)*stone[:, None]; h = h*(1-stone)+stone*(.0012*fbm(P3, (45, 45, 45), 454, 3)+.0004*fine); ro = ro-.10*stone
        col = mix(col, (.20, .15, .10), ss(.16, .0, z+.05*mid)*.65)
        col = mix(col, (.55, .51, .46), ss(.1, .6, blot)*ss(.56, .59, z)*ss(-.58, -.75, y)*ss(.42, .15, np.abs(x))*.8)      # ash on the ledge
        col = mix(col, (.08, .065, .055), ss(.35, .7, fbm(P3, (15, 15, 15), 455, 3))*ss(.55, .59, z)*ss(.5, .2, np.hypot(x, y+.75))*.8)
    elif kind == 'ash':
        g = vn(x*190, y*190, z*190, 460); f1, f2, who = cells(x/.014, y/.014, z/.014, 461)
        col = np.array((.33, .30, .27), F)*(1+.25*mid+.14*g+.08*fine)[:, None]
        col = mix(col, (.62, .59, .54), ss(.0, .6, blot+.5*g)); col = mix(col, (.10, .08, .065), ss(.6, .2, f1)*(who > .86))
        col = mix(col, (.13, .10, .08), ss(.2, .7, fbm(P3, (9, 9, 9), 462, 3))*ss(-.35, -.05, y)*.7)
        h = .0018*ss(.6, .2, f1)+.0007*g; ro = .97+x*0
    elif kind == 'ember':
        f1, f2, who = cells(x/.011, y/.011, z/.011, 470)
        col = np.array((.07, .052, .045), F)*(1+.4*mid+.2*fine)[:, None]
        skin_ = ss(-.2, .35, fbm(P3, (55, 55, 55), 471, 3))*ss(-.1, .8, Nn[2])
        col = mix(col, (.62, .59, .55), skin_*.75); h = .0012*ss(.0, .2, f2-f1)+.0004*fine; ro = .85+x*0
    elif kind == 'door':
        col, h, ro = clay(x, y, z, Nn, x*0); u, v, w = door_frame(x, y, z)
        edge, show = cracks(u+3, v, w); hair = show*ss(.0019, .0002, edge); col = mix(col, (.16, .11, .075), hair*.8); h = h-.001*hair
        st = strokes(u, v-.7, w+Z0); h = h+.0018*G['stroke']*st; col = col*(1+.08*st)[:, None]
        r = np.hypot(u, w-.22)+.06*blot+.03*mid
        col = mix(col, col*np.array((1.15, .78, .55), F), ss(.34, .16, r)*.8)
        col = mix(col, (.06, .048, .04), ss(.25, .06, r-.07*ss(-.1, .1, v))*.75+ss(.24, .34, w)*ss(.0, .5, blot)*.45+ss(.012, .022, v)*.7)
    else:                                                      # wood: the peel and the stacked logs
        if kind == 'peel':
            t, u, v = peel_frame(x, y, z); a1, a2 = u, v
        else:
            t = y; a1, a2 = x, z
        grain = fbm((a1, a2, t), (190, 190, 7) if kind == 'peel' else (95, 95, 9), 480, 3)
        col = np.array((.46, .30, .17), F)*(1+.35*grain+.15*mid+.06*fine)[:, None]; col = mix(col, (.24, .15, .085), ss(.35, .75, np.abs(grain)*1.5)); h = .0006*grain+.00012*fine; ro = .72+.1*mid
        if kind == 'peel':
            Ln = float(np.linalg.norm(PB-PA)); tip = ss(Ln-.22, Ln+.02, t)
            col = mix(col, (.62, .48, .30), ss(-.1, .5, blot)*ss(Ln-.4, Ln-.25, t)*.5); col = mix(col, (.07, .05, .035), tip*(.55+.5*mid)); col = mix(col, (.80, .74, .62), ss(.45, .8, vn(x*420, y*420, z*420, 481))*ss(Ln-.4, Ln-.3, t)*.6)
            col = col*(1-.25*ss(.25, .4, t)*ss(.75, .6, t))[:, None]
        else:
            end = ss(.75, .9, np.abs(Nn[1])); k = x*0; rr = x*0+9
            for a, b, rad, side in LOGS:
                d = np.hypot(x-(a[0]+b[0])/2, z-a[2]); near = d < rr; rr = np.where(near, d, rr)
            ring = np.abs(np.sin((rr+.004*mid)*math.pi/.009))
            cut = np.array((.70, .53, .31), F)*(1+.15*blot)[:, None]; cut = mix(cut, (.40, .26, .14), ss(.6, .95, ring)*.7)
            bark = np.array((.25, .185, .13), F)*(1+.5*fbm(P3, (120, 25, 120), 482, 3))[:, None]
            split_ = ss(.05, .25, fbm(P3, (16, 4, 16), 483, 2))
            col = col+(bark-col)*(1-split_)[:, None]; h = h+(1-split_)*.0018*vn(x*160, y*45, z*160, 484)
            col = col+(cut-col)*end[:, None]; ro = .85+x*0
    col = col*(1-.55*ao)[:, None]
    return np.clip(col, 0, 1), h.astype(F), np.clip(ro, .25, 1).astype(F)

def o_glow(p, P, Nn, M, name, kind, ax):
    "light of the embers: strongest in the clefts and underneath"
    x, y, z = P; f1, f2, who = cells(x/.017, y/.017, z/.017, 490)
    heat = np.clip(.65*ss(.30, .03, f2-f1)+1.1*fbm((x, y, z), (38, 38, 38), 491, 3)+.25*ss(.4, -.5, Nn[2]), 0, 1)
    heat = heat*ss(.36, .12, np.hypot(x, (y+.17)*1.3))*(1-.7*M[:, 4])
    col = np.stack([np.interp(heat, (0, .25, .55, .8, 1), c) for c in ((0, .16, .70, 1, 1), (0, .006, .07, .22, .48), (0, 0, .004, .02, .09))], 1).astype(F)
    return col, x*0, x*0+1

def o_parts(fine):
    k = 1.0 if fine else 2.1
    # name, field, box low, box high, voxel, map, map size
    return [('trough', o_dome, (-.74, -.78, Z0-.014), (.74, .75, Z0+HD+.03), .00288*k, 'dome', 8192, 'dome'),
            ('base', o_base, (-.85, -.93, .003), (.85, .77, .61), .0042*k, 'base', 8192, 'base'),
            ('logs', o_logs, (-.44, -.86, .002), (.44, -.14, .33), .0036*k, 'props', 4096, 'logs'),
            ('ash', o_ash, (-.60, -.73, Z0-.008), (.60, .60, Z0+.10), .0040*k, 'props', 4096, 'ash'),
            ('door', o_door, (.40, -1.09, .0), (1.00, -.80, .52), .0024*k, 'props', 4096, 'door'),
            ('peel', o_peel, (-1.18, -1.12, .0), (-.38, -.28, 1.44), .0026*k, 'props', 4096, 'peel'),
            ('ember', o_ember, (-.40, -.52, Z0), (.42, .27, Z0+.17), .0024*k, 'ember', 2048, 'ember')]

def o_simple(x, y, z):
    "the forms without grain, for the shade in corners"
    d = T.smax(dome_q(x, y, z, 0, RD, HD), -dome_q(x, y, z, 0, RD-WALL, HD-WALL), .01)
    d = T.smax(d, -np.maximum(arch(x, z), y+.30), .01); d = np.maximum(d, Z0-z)
    ring = np.maximum(np.maximum(arch(x, z)-.085, -(y+.745)), np.maximum(y+.52, -arch(x, z))); d = np.minimum(d, np.maximum(ring, Z0-z))
    base = T.smax(T.box(x, y, z, (0, -.06, .30), (.80, .80, .29), .04), -T.box(x, y, z, (0, -.70, .16), (NICHE[0], .52, .24), .05), .01)
    return np.minimum(np.minimum(d, base), z)

def o_split(name, V, Q):
    x, y, z = V[Q].mean(1).T
    if name == 'trough': lab = np.where((y < -.50) & (arch(x, z) < .10), np.where(arch(x, z) < .04, 1, 2), 0)
    elif name == 'base': lab = np.where(z > .515, 1, np.where((np.abs(x) < .47) & (y < -.10) & (y > -.735) & (z < .45), 2, 0))
    else: return [Q]
    return [Q[lab == k] for k in range(3) if (lab == k).any()]

def o_build(out, var, fine, draft):
    import bpy
    global G
    G = OV[var]; W = T.SCAN; groups = {}; total = 0; T.trough_cav = lambda x, y, z: np.where(dome_q(x, y, z, 0, RD-WALL*.55, HD-WALL*.55) < 0, -1.0, 1.0)
    for name, sdf, lo, hi, vox, tag, size, kind in o_parts(fine):
        V, Q = T.nets(sdf, lo, hi, vox)
        N = T.vnormals(V, Q); M = np.zeros((len(V), 7), F)
        for dist, w in ((.018, .5), (.065, .5)):
            Pn = V+N*F(dist); M[:, 4] += w*np.clip(1-o_simple(*Pn.T)/(dist*.75), 0, 1)
        if name == 'ember': M[:, 4] *= .3
        for sq in o_split(name, V, Q):
            u = np.unique(sq); ren = np.zeros(len(V), np.int32); ren[u] = np.arange(len(u)); groups.setdefault((tag, size), []).append((name, kind, None, V[u], ren[sq], N[u], M[u]))
        total += len(Q)*2; log('form', name, len(Q)*2, 'triangles, voxel', round(vox*1000, 2), 'mm')
    log('ALL', total, 'triangles')
    objs = []
    for (tag, size), ms in groups.items():
        size = size//draft
        T.shade = o_shade; UV, col, nm, orm = T.bake(None, ms, size, tag)
        for s_, a, q in (('c', col, 92), ('n', nm, 94), ('r', orm, 88)): T.save(a, f'{out}/{tag}_{s_}.jpg', q)
        del col, nm, orm
        if tag == 'ember':
            T.shade = o_glow; UV, col, nm, orm = T.bake(None, ms, size, tag); T.save(col, f'{out}/{tag}_e.jpg', 92); del col, nm, orm
        m = bpy.data.materials.new('M_oven_'+tag); m.use_nodes = True; n = m.node_tree.nodes; Lk = m.node_tree.links.new; b = n['Principled BSDF']
        def img(s_, nc):
            t = n.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(f'{out}/{tag}_{s_}.jpg')
            if nc: t.image.colorspace_settings.name = 'Non-Color'
            return t
        Lk(img('c', 0).outputs[0], b.inputs['Base Color']); nn = n.new('ShaderNodeNormalMap'); Lk(img('n', 1).outputs[0], nn.inputs['Color']); Lk(nn.outputs[0], b.inputs['Normal']); sp = n.new('ShaderNodeSeparateColor'); Lk(img('r', 1).outputs[0], sp.inputs[0]); Lk(sp.outputs['Green'], b.inputs['Roughness'])
        if tag == 'ember': Lk(img('e', 0).outputs[0], b.inputs['Emission Color']); b.inputs['Emission Strength'].default_value = 2.2
        for (name, kind, ax, V, Q, N, M), uv in zip(ms, UV):
            nm_ = 'oven_'+kind; me = bpy.data.meshes.new(nm_); me.vertices.add(len(V)); me.vertices.foreach_set('co', V.astype(F).ravel()); me.loops.add(Q.size); me.polygons.add(len(Q)); me.loops.foreach_set('vertex_index', Q.astype(np.int32).ravel()); me.polygons.foreach_set('loop_start', np.arange(0, Q.size, 4, dtype=np.int32)); me.update(calc_edges=True)
            l = me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv', uv.astype(F).ravel()); me.materials.append(m); me.polygons.foreach_set('use_smooth', np.full(len(Q), True)); me.update(); o = bpy.data.objects.new(nm_, me); bpy.context.scene.collection.objects.link(o); objs.append(o)
    return objs, total

def o_daylight(samples):
    import bpy
    from mathutils import Vector as Vc
    scans = os.environ.get('PROPS_SCANS', '/tmp/scans'); sc = bpy.context.scene
    bpy.ops.mesh.primitive_plane_add(size=60); fl = bpy.context.object; m = bpy.data.materials.new('earth'); m.use_nodes = True; n = m.node_tree.nodes; Lk = m.node_tree.links.new; b = n['Principled BSDF']; b.inputs['Roughness'].default_value = .95; fl.data.materials.append(m)
    if os.path.exists(scans+'/clay_floor_001/diff.jpg'):
        tc = n.new('ShaderNodeTexCoord'); mp = n.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (.55,)*3; t = n.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(scans+'/clay_floor_001/diff.jpg'); Lk(tc.outputs['Object'], mp.inputs[0]); Lk(mp.outputs[0], t.inputs[0]); hs = n.new('ShaderNodeHueSaturation'); hs.inputs['Saturation'].default_value = .45; hs.inputs['Value'].default_value = 1.0; Lk(t.outputs[0], hs.inputs['Color']); Lk(hs.outputs[0], b.inputs['Base Color'])
    else: b.inputs['Base Color'].default_value = (.22, .17, .12, 1)
    l = bpy.data.lights.new('s', 'SUN'); l.energy = 3.4; l.angle = .015; l.color = (1, .94, .85); o = bpy.data.objects.new('s', l); sc.collection.objects.link(o); o.rotation_euler = Vc((-.55, -.62, .60)).to_track_quat('Z', 'Y').to_euler()
    g_ = bpy.data.lights.new('fire', 'POINT'); g_.energy = 16.0; g_.color = (1, .36, .09); g_.shadow_soft_size = .1; f = bpy.data.objects.new('fire', g_); sc.collection.objects.link(f); f.location = (0, -.14, Z0+.13)
    wo = bpy.data.worlds.new('w'); sc.world = wo; wo.use_nodes = True; g = wo.node_tree.nodes['Background']; g.inputs[0].default_value = (.52, .60, .76, 1); g.inputs[1].default_value = .8
    r = sc.render; r.engine = 'CYCLES'; sc.cycles.samples = samples; sc.cycles.use_denoising = True; sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'; r.threads_mode = 'FIXED'; r.threads = 4
    cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co; cam.clip_start = .01
    return co

OCAM = dict(far=(22, 14, (0, -.1, .72), 5.0, 30), mid=(-26, 20, (-.02, -.35, .82), 1.9, 58), mouth=(10, 12, (0, -.70, .74), .95, 48), clay=(34, 22, None, .30, 46), side=(68, 16, (0, -.2, .7), 3.2, 40))
def o_shot(co, path, view, res):
    import bpy
    from mathutils import Vector as Vc
    az, el, t, dist, fov = OCAM[view]; a, e = math.radians(az), math.radians(el); d = Vc((math.sin(a)*math.cos(e), -math.cos(a)*math.cos(e), math.sin(e)))
    if t is None:
        bpy.context.view_layer.update(); aim = Vc((.30, -.30, 1.10)); ok, p, *_ = bpy.context.scene.ray_cast(bpy.context.evaluated_depsgraph_get(), aim+d*1.2, -d); t = p if ok else aim
    t = Vc(t); co.location = t+d*dist; co.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); co.data.angle = math.radians(fov)
    r = bpy.context.scene.render; r.resolution_x = r.resolution_y = res; r.image_settings.file_format = 'JPEG'; r.image_settings.quality = 93; r.filepath = path; bpy.ops.render.render(write_still=True); log('PICTURE', view)

def run_oven(what, out):
    import bpy, trough
    global T
    T = trough; w = what.split('_'); mode = w[2]
    T.SCAN['planks'] = T.SCAN['planks2'] = None
    bpy.ops.wm.read_factory_settings(use_empty=True)
    trial_ = mode == 'try'; var = w[3] if trial_ else OV_PICK
    objs, total = o_build(out, var, not trial_, 2 if trial_ else 1)
    if mode == 'glb':
        bpy.ops.object.select_all(action='DESELECT')
        for o in objs: o.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]; g = out+'/oven.glb'; bpy.ops.export_scene.gltf(filepath=g, export_format='GLB', export_image_format='AUTO', use_selection=True); b = open(g, 'rb').read(); os.remove(g)
        for i in range(0, len(b), 90_000_000): open(f'{g}.{i//90_000_000:02d}', 'wb').write(b[i:i+90_000_000])
        open(out+'/oven.txt', 'w').write(f'triangles {total}\nglb bytes {len(b)}\nmaps 8192 dome, 8192 base, 4096 small, 2048 embers\n')
    co = o_daylight(40 if trial_ else 64)
    if trial_:
        for v in ('side', 'mouth', 'clay'): o_shot(co, f'{out}/{what}_{v}.jpg', v, 900)
    elif mode == 'pic': o_shot(co, f'{out}/oven_{w[3]}.jpg', w[3], 1600)
    else: o_shot(co, f'{out}/oven_side.jpg', 'side', 1600)
    for f in os.listdir(out):
        if f.endswith(('_c.jpg', '_n.jpg', '_r.jpg', '_e.jpg')): os.remove(os.path.join(out, f))

if __name__ == '__main__': run_bread(sys.argv[1], sys.argv[2])
