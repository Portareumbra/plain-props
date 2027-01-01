"""A feeding trough of five thick boards on two sleepers, pegged."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT = 'weathered_brown_planks', .07
X = 1.20
def parts():
    l = Life(120); U = (0, 0, 1); l.ground(.11, .9).add(DARK, lambda w, n: .75*np.clip((.17-w[:, 2])/.03+.5*noise(w, 8, 2), 0, 1)*(np.abs(w[:, 1]) < .14)*(np.abs(w[:, 0]) < X/2-.02)*(w[:, 2] > .085))
    l.add(WEAR, lambda w, n: np.clip((w[:, 2]-.275)/.02, 0, 1)*np.clip(.5+1.5*noise(w, 14, 3), 0, 1), .006).add(POLISH, lambda w, n: .8*np.clip((w[:, 2]-.25)/.04, 0, 1)*np.exp(-(w[:, 0]/.35)**2)).sun((0, -1, .6), .6).runs(.29, .16, .6, 50)
    B = Bench(120, l, WOOD, (.72, .95), (.15, .35)); u = B.u
    B.board((X-.05, .22, .032), (0, 0, .086), (1, 0, 0), (0, 1, 0), segs=20, cross=5, dents=14)
    for a in (-1, 1):
        y = np.array((0, a*math.sin(.33), math.cos(.33))); B.board((X, .215, .032), (0, a*(.125+.033), .178), (1, 0, 0), y, segs=30, cross=6, dents=18, splits=[(-X/2*a, u(-.04, .04), -X/2*a+a*u(.15, .3), .002, .012)])
        B.board((.335, .20, .034), (a*(X/2-.05), 0, .178), (0, 1, 0), (0, 0, 1), segs=10, cross=5, form=lambda p: p*np.stack([1+.20*np.clip(p[:, 1]/.1, -1, 1)*0+np.clip(p[:, 1]/.1+1, 0, 2)*.12-.12, p[:, 0]*0+1, p[:, 0]*0+1], 1))
        B.board((.44, .085, .070), (a*(X/2-.17), 0, .035), (0, 1, 0), (1, 0, 0), segs=12, edge=.008)
        for b in (-1, 1):
            for z in (.11, .235): B.peg((a*(X/2-.05), b*(.133+(z-.09)*.36+.018), z), (0, b, -.3*1), .0085)
    for q in B.P[:1]: pass
    return B.P






# ==================== the kneading trough on its table ====================
# A second trough, apart from the feeding one above: python fine/trough.py knead_<what> <out folder>  (run with Blender's Python; see tools/trial.py)
#   knead_try_a .. f : one wear try, maps 4096, two pictures.   knead_pic_<view> : maps 8192, one picture.   knead_glb : maps 8192, the model.
# Form is a distance field meshed by surface nets; every map is counted from the place in space, so no seam shows and parts stay in one grain.
import os, sys, time
T0 = time.time(); F = np.float32
def log(*a): print(f'[{time.time()-T0:5.0f}s]', *a, flush=True)
def ss(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)
def hsh(i, j, k, s):
    h = (i.astype(np.uint32)*np.uint32(374761393)+j.astype(np.uint32)*np.uint32(668265263)+k.astype(np.uint32)*np.uint32(2246822519)+np.uint32(s*1013904223 % 4294967291))
    h = (h ^ (h >> np.uint32(13)))*np.uint32(1274126177); return ((h ^ (h >> np.uint32(16))) & np.uint32(0xffffff)).astype(F)/F(16777215)
def vn(x, y, z, s):
    "value noise, -1..1, cell 1"
    i, j, k = np.floor(x), np.floor(y), np.floor(z); u, v, w = x-i, y-j, z-k; u = u*u*(3-2*u); v = v*v*(3-2*v); w = w*w*(3-2*w); i = i.astype(np.int64); j = j.astype(np.int64); k = k.astype(np.int64); r = 0
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1): r = r+hsh(i+a, j+b, k+c, s)*(u if a else 1-u)*(v if b else 1-v)*(w if c else 1-w)
    return (r*2-1).astype(F)
def fbm(P, f, s, oct=3):
    r = 0; a = 1
    for o in range(oct): r = r+a*vn(P[0]*f[0]*2**o, P[1]*f[1]*2**o, P[2]*f[2]*2**o, s+o*17); a *= .5
    return r/1.5
def scallop(P, f, s):
    "hollow blows of a tool: 0 at the ridges, 1 in the middle of a blow (nearest of jittered points)"
    x, y, z = (P[i]*F(f[i]) for i in range(3)); i, j, k = (np.floor(q).astype(np.int64) for q in (x, y, z)); best = np.full(x.shape, 9., F)
    for a in (-1, 0, 1):
        for b in (-1, 0, 1):
            for c in (-1, 0, 1):
                d = (x-(i+a)-hsh(i+a, j+b, k+c, s))**2+(y-(j+b)-hsh(i+a, j+b, k+c, s+1))**2+(z-(k+c)-hsh(i+a, j+b, k+c, s+2))**2; best = np.minimum(best, d)
    return np.clip(1-best/.75, 0, 1)
def box(X, Y, Z, c, h, r):
    qx, qy, qz = np.abs(X-c[0])-h[0]+r, np.abs(Y-c[1])-h[1]+r, np.abs(Z-c[2])-h[2]+r
    return np.sqrt(np.maximum(qx, 0)**2+np.maximum(qy, 0)**2+np.maximum(qz, 0)**2)+np.minimum(np.maximum(np.maximum(qx, qy), qz), 0)-r
def smax(a, b, k): h = np.clip(.5-.5*(b-a)/k, 0, 1); return b*(1-h)+a*h+k*h*(1-h)
def smin(a, b, k): return -smax(-a, -b, k)
def stick(X, Y, Z, a, b, r0, r1, side=8, seed=1):
    "a rod hewn with flats from a to b"
    a = np.array(a, F); d = np.array(b, F)-a; L = float(np.linalg.norm(d)); d /= L; e = np.cross(d, (0, 1, 0) if abs(d[1]) < .9 else (1, 0, 0)); e /= np.linalg.norm(e); g = np.cross(d, e)
    qx, qy, qz = X-a[0], Y-a[1], Z-a[2]; t = qx*d[0]+qy*d[1]+qz*d[2]; u = qx*e[0]+qy*e[1]+qz*e[2]; v = qx*g[0]+qy*g[1]+qz*g[2]
    rad = r0+(r1-r0)*np.clip(t/L, 0, 1); an = np.arctan2(v, u); an = an+.25*np.sin(t*9+seed); st = 2*math.pi/side; an = (an % st)-st/2; ro = np.hypot(u, v)*np.cos(an)
    return smax(ro-rad, np.abs(t-L/2)-L/2, .006)

def nets(sdf, lo, hi, vox):
    "surface nets: distance field over a box -> points, quads"
    n = [int((hi[i]-lo[i])/vox)+4 for i in range(3)]; ax = [(F(lo[i]-1.5*vox)+np.arange(n[i], dtype=F)*F(vox)) for i in range(3)]; S = np.empty(n, F)
    for i in range(0, n[0], 24): X, Y, Z = np.meshgrid(ax[0][i:i+24], ax[1], ax[2], indexing='ij'); S[i:i+24] = sdf(X, Y, Z, vox)
    neg = S < 0; c = [neg[a:n[0]-1+a, b:n[1]-1+b, d:n[2]-1+d] for a in (0, 1) for b in (0, 1) for d in (0, 1)]; cnt = sum(q.view(np.uint8) for q in c); act = (cnt > 0) & (cnt < 8); del c, cnt
    I = np.argwhere(act); m = len(I); idx = np.full(act.shape, -1, np.int32); idx[act] = np.arange(m, dtype=np.int32)
    acc = np.zeros((m, 3), F); w = np.zeros(m, F)
    for axis in range(3):
        o = [q for q in range(3) if q != axis]
        for u in (0, 1):
            for v in (0, 1):
                p = I.copy(); p[:, o[0]] += u; p[:, o[1]] += v; q = p.copy(); q[:, axis] += 1; a = S[tuple(p.T)]; b = S[tuple(q.T)]; k = (a < 0) != (b < 0); t = a[k]/(a[k]-b[k]); pt = p[k].astype(F); pt[:, axis] += t; acc[k] += pt; w[k] += 1
    V = acc/w[:, None]*F(vox)+np.array([ax[0][0], ax[1][0], ax[2][0]], F); del acc, w
    quads = []
    for axis in range(3):
        o = [(axis+1) % 3, (axis+2) % 3]; s0 = [slice(None)]*3; s1 = [slice(None)]*3; s0[axis] = slice(0, -1); s1[axis] = slice(1, None); cr = neg[tuple(s0)] != neg[tuple(s1)]
        E = np.argwhere(cr); E = E[(E[:, o[0]] > 0) & (E[:, o[1]] > 0) & (E[:, o[0]] < n[o[0]]-1) & (E[:, o[1]] < n[o[1]]-1)]; flip = ~neg[tuple(E.T)]; ring = []
        for du, dv in ((-1, -1), (0, -1), (0, 0), (-1, 0)): p = E.copy(); p[:, o[0]] += du; p[:, o[1]] += dv; ring.append(idx[tuple(p.T)])
        Q = np.stack(ring, 1); Q[flip] = Q[flip][:, ::-1]; quads.append(Q)
    return V.astype(F), np.concatenate(quads)

# ---------------------------------------------------------------- the piece
TOP, TL, TW = .640, 1.50, .60                     # table: upper face, length, width
L_, H_ = 1.06, .170                               # trough: length, height
class Piece:
    def __init__(s, var): s.seed = 'abcdef'.index(var)*101+7; r = np.random.default_rng(s.seed); s.r = r; s.wear = (1.0, 1.35, .75, 1.15, 1.6, .9)['abcdef'.index(var)]; s.flour = (1.0, .7, 1.3, .85, 1.0, 1.5)['abcdef'.index(var)]
def ragged(X, Y, Z, s, amp, f, seed): return amp*fbm((X, Y, Z), (f, f, f), seed, 2)
def trough_outer(p, X, Y, Z):
    z = Z-TOP; t = np.clip(z/H_, 0, 1); hw = .150+.068*t**.55; hl = L_/2-.055*(1-t)**1.6
    d = smax(np.abs(Y-.004*np.sin(X*5))-hw, np.abs(X)-hl, .055); top = H_-.014*p.wear*np.exp(-((X-.04)/.20)**2)*ss(-.02, -.16, Y)-.006*np.exp(-((X+.22)/.10)**2)*ss(.02, .16, Y)
    return smax(smax(d, z-top, .012), -z, .016)
def trough_cav(X, Y, Z):
    z = Z-TOP; t = np.clip((z-.048)/(H_-.048), 0, 1); hw = .112+.068*t**.5; hl = L_/2-.115+.045*t**.5
    return smax(smax(np.abs(Y)-hw, np.abs(X)-hl, .075), .048-z, .055)
def f_trough(p):
    def sdf(X, Y, Z, vox):
        o = trough_outer(p, X, Y, Z); cav = trough_cav(X, Y, Z); d = smax(o, -cav, .010)
        for sx in (-1, 1):                          # a lug at each end, left from the same log
            lug = box(X, Y, Z, (sx*(L_/2+.012), .005, TOP+H_-.040), (.050, .075-.006*sx, .022), .018); lug = smax(lug, -box(X, Y, Z, (sx*(L_/2+.020), .005, TOP+H_-.068), (.020, .05, .016), .014), .008); d = smin(d, smax(lug, -cav, .008), .014)
        near = np.abs(d) < .012; x, y, z = X[near], Y[near], Z[near]; q = d[near]; out = o[near] > -.008; inn = cav[near] < .008
        q += np.where(inn, .0022*scallop((x, y, z), (17, 30, 30), p.seed+3)*(1-.6*ss(TOP+.10, TOP+.05, z)), 0)          # adze hollows inside, worn smooth at the floor
        q += np.where(out & ~inn, .0026*scallop((x, y, z), (15, 27, 27), p.seed+9), 0)
        q += .0009*fbm((x, y, z), (14, 60, 60), p.seed+11)
        g = vn(x*4, (y+z*.6)*230, z*40, p.seed+13); q += .0010*ss(.55, .9, g)*ss(-.2, .4, fbm((x, y, z), (7, 12, 12), p.seed+14))   # checks opened along the grain
        d[near] = q
        # the split from the right end, followed the grain; and blows on the rim
        yc = .052+.006*np.sin(X*31)+.004*vn(X*45, X*0, X*0, p.seed+5); w = .0030*np.clip((X-.30)/.23, 0, 1); d = np.maximum(d, -np.maximum(np.maximum(np.abs(Y-yc-.12*(Z-TOP-.10))-w, .30-X), TOP+.055-Z))
        for i in range(int(7*p.wear)):
            g = np.random.default_rng(p.seed*31+i); cx = g.uniform(-.5, .5); cy = g.choice((-1, 1))*g.uniform(.20, .222); rr = g.uniform(.008, .022); d = np.maximum(d, -(np.sqrt(((X-cx)/1.6)**2+(Y-cy)**2+(Z-TOP-H_-.002)**2)-rr+.002*vn(X*150, Y*150, Z*150, i)))
        return d
    return sdf
def f_cleat(cx, cy, cz, along, hl, hw, th):
    "butterfly piece let into the wood across a split"
    def sdf(X, Y, Z, vox):
        if along == 0: a, b = X-cx, Y-cy
        else: a, b = Y-cy, X-cx
        w = hw*(.45+.55*np.abs(a)/hl); return smax(smax(np.abs(a)-hl, np.abs(b)-w, .003), np.abs(Z-cz)-th, .003)+.0005*fbm((X, Y, Z), (90, 90, 90), 5, 2)
    return sdf
def f_plank(p, side):
    yc = side*(TW/4+.002); ln = TL/2-(0 if side < 0 else .014); off = (0 if side < 0 else -.009)
    def sdf(X, Y, Z, vox):
        d = box(X, Y+.0025*vn(X*7, X*0, X*0, p.seed+side+2), Z, (off, yc, TOP-.034), (ln, TW/4-.0025, .034), .008)
        near = np.abs(d) < .012; x, y, z = X[near], Y[near], Z[near]; q = d[near]; up_ = z > TOP-.012
        q += np.where(up_, .0013*scallop((x, y, z), (11, 26, 26), p.seed+21+side)*(1-.7*np.exp(-(x/.4)**2)), .0030*scallop((x, y, z), (12, 22, 22), p.seed+23+side))
        q += .0008*fbm((x, y, z), (10, 45, 45), p.seed+25+side)+.012*p.wear*np.clip(fbm((x, y, z), (9, 16, 16), p.seed+27+side)-.35, 0, 1)*ss(.02, .0, np.abs(np.abs(y-yc)-TW/4))
        g = vn(x*3, y*210, z*50, p.seed+29+side); q += .0011*ss(.6, .92, g)*ss(-.1, .45, fbm((x, y, z), (5, 11, 11), p.seed+30))
        # cuts of the scraper and knife across the face
        rr = np.random.default_rng(p.seed+side+40)
        for i in range(int(46*p.wear)):
            cx, cy = rr.normal(0, .42), yc+rr.uniform(-.13, .13); an = rr.normal(1.45, .35); ln_ = rr.uniform(.015, .07); u = (x-cx)*math.cos(an)+(y-cy)*math.sin(an); v = -(x-cx)*math.sin(an)+(y-cy)*math.cos(an); k = up_ & (np.abs(u) < ln_) & (np.abs(v) < .002); q[k] += .0009*(1-np.abs(v[k])/.002)*(1-(u[k]/ln_)**2)
        d[near] = q
        if side < 0: yk = yc-.060+.004*np.sin(X*40); w = .0028*np.clip((-X-.42)/.3, 0, 1); d = np.maximum(d, -np.maximum(np.maximum(np.abs(Y-yk)-w, X+.42), TOP-.050-Z))
        for sx in (-1, 1):                            # through tenons of the legs show in the face
            d = np.maximum(d, -np.maximum(np.hypot(X-sx*.665, Y-side*.205)-.0285, TOP-.03-Z))
        return d
    return sdf
def leg_ends(sx, sy): return (sx*.725, sy*.285, 0), (sx*.665, sy*.205, TOP-.004)
def f_leg(p, sx, sy):
    a, b = leg_ends(sx, sy)
    def sdf(X, Y, Z, vox):
        d = stick(X, Y, Z, a, b, .040, .043, 8, sx*2+sy+p.seed); d = smin(d, stick(X, Y, Z, (b[0], b[1], TOP-.09), (b[0], b[1], TOP-.0015), .029, .027, 12), .004)
        d = np.maximum(d, -Z); near = np.abs(d) < .01; x, y, z = X[near], Y[near], Z[near]; q = d[near]
        q += .0020*scallop((x, y, z), (38, 38, 13), p.seed+51+sx+sy*3)*(z < TOP-.075)+.0008*fbm((x, y, z), (60, 60, 10), p.seed+53)+.006*p.wear*np.clip(fbm((x, y, z), (28, 28, 28), p.seed+55)-.25, 0, 1)*ss(.07, 0, z)
        an = np.arctan2(y-sy*.25, x-sx*.69); q += .0016*ss(.75, .97, vn(an*9, an*3, z*3, p.seed+57+sx)); d[near] = q
        k = .0016*np.clip((Z-TOP+.02)/.01, 0, 1); return np.maximum(d, -np.maximum(np.abs((X-b[0])*.8+(Y-b[1])*.6*sy)-k, TOP-.03-Z))      # the slot of the wedge
    return sdf
def f_wedge(sx, sy):
    b = leg_ends(sx, sy)[1]
    def sdf(X, Y, Z, vox): u = (X-b[0])*.8+(Y-b[1])*.6*sy; v = -(X-b[0])*.6*sy+(Y-b[1])*.8; return smax(smax(np.abs(u)-.0022, np.abs(v)-.025, .001), np.abs(Z-TOP+.011)-.0118, .001)
    return sdf
def f_rail(p, a, b, r, seed):
    def sdf(X, Y, Z, vox):
        d = stick(X, Y, Z, a, b, r, r*.93, 6, seed); near = np.abs(d) < .008; d[near] += .0015*scallop((X[near], Y[near], Z[near]), (30, 30, 30), seed)+.0007*fbm((X[near], Y[near], Z[near]), (45, 45, 45), seed+1); return d
    return sdf
def scraper(X, Y, Z):
    "a thin wooden dough knife with a thick back, lying in the trough"
    c, s = math.cos(.45), math.sin(.45); x = (X+.27)*c+(Y-.005)*s; y = -(X+.27)*s+(Y-.005)*c; z = Z-TOP-.066-.06*x
    d = smax(smax(np.hypot(x*.75, y+.015)-.058, -y-.012, .006), np.abs(z)-(.0022+.0065*ss(.0, .035, y)), .002); return smin(d, box(x, y, z, (.075, .022, .003), (.035, .011, .007), .006), .01)
def f_scraper(X, Y, Z, vox): return scraper(X, Y, Z)
# round 4: flour lies in the hollow (floor or heap, whichever is higher), a heap to one end, thin dust elsewhere, finger drags where dough was pulled
FLOURS = dict(a=(1.0, 1.0, 1.0), b=(1.35, .8, 1.2), c=(.85, 1.35, .9))      # heap, spread of the thin layer, depth of the drags
FVAR = 'a'
FLOOR = .0482
def drags(X, Y):
    "four finger tracks from the lump towards the middle; returns (cut, raised sides)"
    cut = X*0; side = X*0
    for i, (x0, y0, x1, y1, bow, w) in enumerate(((.085, -.052, -.085, -.030, .016, .0085), (.078, -.026, -.125, .002, .020, .0095), (.080, .004, -.105, .030, .015, .0090), (.092, .032, -.055, .058, .010, .0072))):
        t = np.clip((x0-X)/(x0-x1), 0, 1); yc = y0+(y1-y0)*t+bow*np.sin(math.pi*t)+.0025*vn(X*55, X*0, X*0, 170+i); d = np.hypot(Y-yc, np.maximum(np.maximum(X-x0, x1-X), 0))
        wt = w*(1-.35*t)+.0012*vn(X*120, Y*120, X*0, 180+i); cut = np.maximum(cut, np.exp(-(d/wt)**4)*(1-.45*t*t)); side = np.maximum(side, np.exp(-((d-wt*1.35)/(wt*.38))**2)*(1-.4*t))
        side = np.maximum(side, 1.6*np.exp(-((X-x1+.004)**2+(Y-(y1+bow*0))**2)/.00007))          # pushed up where the finger left off
    return cut, side*(1-cut)
def flour_h(p, X, Y):
    heap, spread, dd = FLOURS[FVAR]; O = X*0
    warp = .030*fbm((X, Y, O), (17, 17, 1), p.seed+64, 3); xx = X+warp; yy = Y+.8*.030*fbm((X, Y, O), (19, 19, 1), p.seed+65, 3)
    thin = np.exp(-(((xx-.04)/(.20*spread))**4+((yy-.005)/(.098*spread))**4)); patch = fbm((X, Y, O), (24, 24, 1), p.seed+61, 4)
    h = .0430+.0105*thin+.0085*patch
    big = np.exp(-(((xx-.315)/.085)**2+((yy-.030)/.078)**2))+.55*np.exp(-(((xx-.262)/.050)**2+((yy+.055)/.045)**2))+.45*np.exp(-(((xx-.37)/.05)**2+((yy+.02)/.085)**2))
    h = h+.036*heap*big*(1+.22*fbm((X, Y, O), (34, 34, 1), p.seed+66, 3))
    h = np.maximum(h, .0600*np.exp(-(((xx+.275)/.085)**4+((yy+.01)/.062)**4))+.004*patch)        # what the knife lies in
    cut, side = drags(X, Y); h = h-.0085*dd*cut+.0036*dd*side*ss(.046, .052, h)
    h -= .010*np.exp(-((X-.275)**2+(Y-.01)**2)/.0007)*heap                                      # a hand took a fistful from the heap
    g = vn(X*330, Y*330, O, p.seed+67); g2 = vn(X*105, Y*105, O, p.seed+68)
    return h+.0011*fbm((X, Y, O), (75, 75, 1), p.seed+62, 2)+.0013*ss(.35, .8, g)+.0022*ss(.45, .8, g2)
def f_flour(p):
    def sdf(X, Y, Z, vox):
        d = np.maximum(trough_cav(X, Y, Z)-.0035, Z-TOP-flour_h(p, X, Y)); return smax(d, -scraper(X, Y, Z), .004)
    return sdf
def tears(x, y, z):
    "short tears in the skin of the dough, 0..1"
    out = x*0
    for i, (cx, cy, cz, ax, ay, L, w) in enumerate(((.125, -.052, .100, 1, .55, .022, .0028), (.100, .022, .098, .25, 1, .018, .0024), (.190, -.038, .110, 1, -.35, .014, .0020), (.078, -.016, .072, .4, 1, .020, .0032), (.215, .020, .095, -.5, 1, .012, .0018))):
        n = math.hypot(ax, ay); ux, uy = ax/n, ay/n; a = (x-cx)*ux+(y-cy)*uy; b = -(x-cx)*uy+(y-cy)*ux+.0028*vn(x*260, y*260, z*260, 190+i)
        out = np.maximum(out, np.exp(-(b/(w*np.clip(1-(a/L)**2, .02, 1)))**2)*ss(1.05, .8, np.abs(a)/L)*ss(.036, .022, np.abs(z-TOP-cz)))
    return out
def f_dough(p):
    "what dried: lumps in the corners, a strip in the joint of the table, crumbs"
    r = np.random.default_rng(p.seed+70); B = []
    for i in range(34):                      # crusts on the walls just above the flour and in the four corners
        x = r.choice((-1, 1))*r.uniform(.30, .43) if i % 2 else r.uniform(-.40, .40); y = r.choice((-1, 1))*r.uniform(.11, .175); z = TOP+r.uniform(.058, .112); B.append((x, y, z, r.uniform(.006, .021), r.uniform(.001, .007), 1))
    for i in range(46):                      # crumbs and pats on the table
        x = r.uniform(-.70, .70); y = r.choice((-1, 1))*r.uniform(.225, .285); B.append((x, y, TOP-.0004, r.uniform(.002, .011)*(1.9 if i < 5 else 1), r.uniform(.0009, .0024), 0))
    def sdf(X, Y, Z, vox):
        d = np.full(X.shape, .05, F); x0, x1 = X.min(), X.max()
        for x, y, z, rx, rz, wall in B:
            if x+rx*2 < x0 or x-rx*2 > x1: continue
            if wall: g = np.maximum(np.sqrt(((X-x)/1.8)**2+(Y-y)**2*.35+((Z-z)*1.4)**2)-rx*(.75+1.1*fbm((X, Y, Z), (75, 75, 75), 31, 3)), np.abs(trough_cav(X, Y, Z)+.0004)-.0011-rz*.18)
            else: g = (np.sqrt(((X-x)/rx)**2+((Y-y)/(rx*.8))**2+((Z-z)/rz)**2)-1+.9*fbm((X, Y, Z), (170, 170, 170), 33, 2))*rz*.8
            d = np.minimum(d, g)
        d = np.minimum(d, np.maximum(np.maximum(np.abs(Y-.0005)-.0045, np.abs(Z-TOP+.007)-.0042), .02-vn(X*26, X*0, X*0, p.seed+71)*.25+np.abs(X)-.72))
        near = np.abs(d) < .008; d[near] += .0012*fbm((X[near], Y[near], Z[near]), (130, 130, 130), p.seed+72)
        q = (np.sqrt(((X-.150)/.105)**2+((Y-.004)/.082)**2+((Z-TOP-.066)/.052)**2)-1)*.055
        q = smax(q, -(np.sqrt((X-.165)**2+(Y-.006)**2+(Z-TOP-.140)**2)-.034), .016); q = smin(q, (np.sqrt(((X-.225)/1.4)**2+(Y+.035)**2+((Z-TOP-.068)*1.5)**2)-.035), .018)
        q += .0045*np.exp(-((Y-.012-.35*(X-.15)-.012*np.sin(X*60))/.006)**2)*ss(TOP+.07, TOP+.10, Z)
        tail = (np.sqrt(((X-.078)/.050)**2+((Y+.006+.10*(X-.078))/(.017+.22*np.clip(X-.05, 0, .06)))**2+((Z-TOP-.058)/.016)**2)-1)*.014
        q = smin(q, tail+.0025*fbm((X, Y, Z), (60, 140, 140), p.seed+74, 2), .020); q += .0030*tears(X, Y, Z)
        q = np.maximum(q+.004*fbm((X, Y, Z), (24, 24, 24), p.seed+73, 3), trough_cav(X, Y, Z)+.002); return np.minimum(d, q)
    return sdf

def parts_knead(p, fine):
    "name, distance field, box, voxel, map it goes to, grain axis (point, direction), kind"
    v = .0016 if fine else .003
    out = [('trough', f_trough(p), (-L_/2-.07, -.24, TOP-.002), (L_/2+.07, .24, TOP+H_+.004), v, 'trough', ((.0, .05, TOP-.075), (1, .012, .02)), 'wood'),
           ('tcleat', f_cleat(.498, .052, TOP+H_-.0065, 1, .030, .017, .0068), (.47, .01, TOP+H_-.02), (.525, .095, TOP+H_+.006), .0009, 'trough', ((.4, .4, TOP), (0, 1, 0)), 'cleat'),
           ('scraper', f_scraper, (-.40, -.09, TOP+.04), (-.14, .11, TOP+.095), .0011, 'trough', ((-.2, -.2, TOP), (1, .45, 0)), 'cleat'),
           ('flour', f_flour(p), (-.47, -.19, TOP+.04), (.47, .19, TOP+.10), v, 'flour', ((0, 0, 0), (1, 0, 0)), 'flour'),
           ('dough', f_dough(p), (-.74, -.295, TOP-.014), (.74, .295, TOP+.16), .0012 if fine else .002, 'flour', ((0, 0, 0), (1, 0, 0)), 'dough')]
    for s in (-1, 1):
        out.append((f'plank{s+1}', f_plank(p, s), (-TL/2-.012, s*TW/4-TW/4-.006, TOP-.072), (TL/2+.006, s*TW/4+TW/4+.008, TOP+.002), v, 'table', ((0, s*.17+.03*s, TOP-.15-.04*s), (1, .016*s, .008)), 'wood'))
    out.append(('cleat', f_cleat(-.61, -.212, TOP-.009, 1, .040, .023, .0092), (-.64, -.256, TOP-.022), (-.58, -.168, TOP+.002), .0009, 'table', ((-.6, -.6, TOP), (0, 1, 0)), 'cleat'))
    for sx in (-1, 1):
        for sy in (-1, 1):
            a, b = leg_ends(sx, sy); lo = [min(a[i], b[i])-.05 for i in range(3)]; hi = [max(a[i], b[i])+.05 for i in range(3)]; lo[2] = -.002; hi[2] = TOP+.001
            out.append((f'leg{sx}{sy}', f_leg(p, sx, sy), lo, hi, v, 'table', (a, tuple(np.array(b)-a)), 'leg'))
            out.append((f'wedge{sx}{sy}', f_wedge(sx, sy), (b[0]-.03, b[1]-.03, TOP-.026), (b[0]+.03, b[1]+.03, TOP+.003), .0008, 'table', (b, (-.6*sy, .8, 0)), 'cleat'))
        a = (sx*.707, -.268, .18); b = (sx*.707, .268, .18); out.append((f'rail{sx}', f_rail(p, a, b, .022, p.seed+sx+80), (a[0]-.03, -.28, .15), (a[0]+.03, .28, .21), v*1.2, 'table', (a, (0, 1, 0)), 'leg'))
    a = (-.707, .02, .18); b = (.707, .02, .18); out.append(('stretcher', f_rail(p, a, b, .025, p.seed+90), (-.72, -.015, .145), (.72, .055, .215), v*1.2, 'table', (a, (1, 0, 0)), 'leg'))
    return out

# ---------------------------------------------------------------- maps
def load(path):
    try:
        import bpy; im = bpy.data.images.load(path); w, h = im.size; a = np.empty(w*h*4, F); im.pixels.foreach_get(a); bpy.data.images.remove(im); return a.reshape(h, w, 4)[..., :3]
    except Exception as x:
        log('no scan', path, x); g = np.random.default_rng(1).uniform(.25, .55, (512, 512, 1)).astype(F); return np.repeat(g, 3, 2)
def samp(img, u, v):
    h, w = img.shape[:2]; x = (u % 1)*w-.5; y = (v % 1)*h-.5; i = np.floor(x).astype(np.int32); j = np.floor(y).astype(np.int32); fx = (x-i)[:, None]; fy = (y-j)[:, None]
    return (img[j % h, i % w]*(1-fx)+img[j % h, (i+1) % w]*fx)*(1-fy)+(img[(j+1) % h, i % w]*(1-fx)+img[(j+1) % h, (i+1) % w]*fx)*fy
def vnormals(V, Q):
    N = np.zeros_like(V); a, b, c, d = (V[Q[:, i]] for i in range(4)); fn = np.cross(c-a, d-b)
    for i in range(4):
        for k in range(3): N[:, k] += np.bincount(Q[:, i], fn[:, k], len(V)).astype(F)
    return N/(np.linalg.norm(N, axis=1, keepdims=True)+1e-12)
def masks(p, name, kind, V, N):
    "per point: flour, dough smear, polish, grime, cavity/shade, raw (fresh broken), silver"
    x, y, z = V.T; P = (x, y, z); m = np.zeros((len(V), 7), F); nz = fbm(P, (9, 9, 9), p.seed+100, 4); n2 = fbm(P, (34, 34, 34), p.seed+101, 3); up_ = np.clip(N[:, 2], 0, 1)
    cav = trough_cav(x, y, z); o = trough_outer(p, x, y, z)
    if name == 'trough':
        inn = ss(.012, .002, cav); low = ss(TOP+.125, TOP+.062, z)
        near = ss(-.0090, .0005, flour_h(p, x, y)-np.maximum(z-TOP, FLOOR))*low; dust = ss(-.05, .55, fbm(P, (13, 19, 19), p.seed+120, 4))*.30+.07+.16*ss(.1, .6, n2)
        m[:, 0] = p.flour*np.clip(inn*(near*.80+dust*(.45+.55*low))*ss(-.2, .5, up_+.4*n2)+inn*ss(.5, .95, n2+low*.4)*.22 + (1-inn)*ss(.55, .95, up_)*ss(-.2, .5, nz)*.55 + (1-inn)*ss(.1, .8, nz+n2*.6-.35)*.35, 0, 1)
        m[:, 1] = np.clip(inn*ss(.12, .55, fbm(P, (16, 16, 30), p.seed+103, 4)-(z-TOP-.085)*5)+.6*ss(.35, .6, nz)*ss(TOP+.08, TOP+.17, z)*(1-inn), 0, 1)
        m[:, 2] = np.clip(ss(TOP+H_-.035, TOP+H_-.006, z)*(.55+.45*np.exp(-(x/.28)**2))+ss(L_/2-.02, L_/2+.04, np.abs(x))*.8, 0, 1)
        m[:, 3] = np.clip((1-inn)*(ss(TOP+.07, TOP+.005, z)*.8+.35*ss(-.1, .6, nz)), 0, 1)
        m[:, 4] = np.clip(ss(TOP+.018, TOP, z)*.6+inn*ss(TOP+.09, TOP+.05, z)*.2, 0, 1)
    elif name.startswith('plank'):
        top = ss(TOP-.006, TOP-.001, z)*ss(.5, .9, N[:, 2]); under = ss(.0, -.6, N[:, 2]); foot = ss(.07, -.004, o)
        dust = np.clip(.34+.55*fbm(P, (3, 4, 4), p.seed+104, 3)+.12*n2, 0, 1); ring = np.exp(-((o-.028-.02*nz)/.022)**2)
        m[:, 0] = p.flour*top*np.clip(dust*.46+ring*.34*ss(-.4, .5, n2), 0, 1)
        m[:, 1] = top*ss(.55, .85, fbm(P, (13, 30, 30), p.seed+105, 4))*.42
        m[:, 2] = np.clip(ss(.20, .30, np.abs(y))*ss(TOP-.03, TOP, z)+ss(.69, .75, np.abs(x))*ss(TOP-.02, TOP, z)*.7, 0, 1)
        m[:, 3] = np.clip(under*.8+(1-top)*(.35+.4*nz)+top*ss(.25, .7, fbm(P, (7, 7, 7), p.seed+106))*.35+foot*top*.25, 0, 1)
        joint = np.exp(-(y/.006)**2); m[:, 4] = np.clip(joint*.8+under*.5+ss(.006, .0, np.abs(o))*top*.5, 0, 1)
    elif kind == 'leg':
        m[:, 3] = np.clip(ss(.16, .0, z+.03*nz)+.30*ss(-.1, .6, nz)+ss(TOP-.11, TOP-.07, z)*.5, 0, 1); m[:, 2] = np.clip(ss(.44, .58, z)*ss(-.3, .5, nz)*.6+np.exp(-((z-.18)/.03)**2)*.7*up_, 0, 1); m[:, 0] = p.flour*(up_*ss(-.1, .5, nz)*.6+ss(.25, .6, z)*ss(.35, .7, nz+n2*.4)*.3); head = ss(TOP-.012, TOP-.004, z); m[:, 3] *= 1-.8*head; m[:, 4] = ss(TOP-.10, TOP-.066, z)*.4*(1-head)
    else: m[:, 0] = p.flour*ss(.2, .8, nz+n2)*.35; m[:, 2] = .25
    return m
SCAN = {}
def wood(P, Nn, ax, seed, kind):
    "colour and height of wood at places P (3, n): rings round the heart line, rays, pores, the scan laid along the grain"
    a = np.array(ax[0], F); d = np.array(ax[1], F); d /= np.linalg.norm(d); e = np.cross(d, (0, 0, 1) if abs(d[2]) < .9 else (0, 1, 0)); e /= np.linalg.norm(e); g = np.cross(d, e)
    q = P-a[:, None]; t = d @ q; u = e @ q; v = g @ q; r = np.hypot(u, v); an = np.arctan2(v, u)
    wob = .006*vn(t*5, u*14, v*14, seed)+.0015*vn(t*22, u*60, v*60, seed+1)
    ring = ((r+wob)/.0052) % 1; late = ss(.55, .80, ring)*ss(1.0, .90, ring)
    img = SCAN['planks']; s = samp(img, t/1.7+seed*.137, (an*(r*.5+.07))/1.7+seed*.31); s2 = samp(SCAN['planks2'], t/1.1+.4, (an*.12+r*.6)/1.1)
    lum = s.mean(1)/max(float(img.mean()), 1e-3); lum2 = s2.mean(1)/max(float(SCAN['planks2'].mean()), 1e-3)
    pore = ss(.35, .75, vn(t*140, u*1500, v*1500, seed+2))*(.35+.65*(1-late)); ray = ss(.55, .85, vn(an*190, t*26, r*40, seed+3)); fib = vn(t*45, u*800, v*800, seed+4)
    col = np.array((.535, .405, .275), F)*(lum**.60*lum2**.35*(1-.30*late+.09*fib)*(1-.32*pore)*(1+.16*ray)*(1+.18*vn(t*3, u*22, v*22, seed+5)))[:, None]
    h = .00022*late+.00012*fib-.00035*pore+.00035*(lum-1)
    end = ss(.62, .96, np.abs(d @ Nn))
    if end.any():
        er = ((r+wob+.0035*vn(u*55, v*55, t*8, seed+8)+.0011*vn(u*260, v*260, t*30, seed+9))/(.0046*(1+.35*vn(r*90, t*0, t*0, seed+10)))) % 1; elate = ss(.45, .85, er)*ss(1.0, .86, er); ck = ss(.975, .998, 1-np.abs(vn(an*5+r*12, r*5, t*2, seed+6)))*ss(.02, .07, r); ec = np.array((.46, .345, .23), F)*((1-.24*elate)*(1+.14*vn(u*38, v*38, t*9, seed+11))*(1-.30*ss(.3, .7, vn(u*900, v*900, t*50, seed+7)))*(1+.4*ray)*(1-.7*ck))[:, None]
        col = col*(1-end[:, None])+ec*end[:, None]; h = h*(1-end)+(.00016*elate-.0006*ck)*end
    return col.astype(F), h.astype(F)
def shade(p, P, Nn, M, name, kind, ax):
    seed = p.seed+sum(map(ord, name)); n = P.shape[1]; x, y, z = P
    fine = vn(x*900, y*900, z*900, seed+50); speck = vn(x*320, y*320, z*320, seed+51); mid = fbm((x, y, z), (38, 38, 38), seed+52, 3)
    fl, dg, pol, grm, cav, raw, sil = M.T
    if kind == 'flour':
        col = np.array((.800, .738, .612), F)*(1+.06*fine+.06*mid+.07*vn(x*130, y*130, z*130, seed+61))[:, None]; bran = ss(.72, .90, speck); col = col+(np.array((.52, .39, .22), F)-col)*(bran*.65)[:, None]; h = .00045*fine+.0005*mid+.00035*speck; ro = .95+.04*fine
        thick = z-TOP-FLOOR; gr = .5*vn(x*620, y*620, z*620, seed+62)+.35*vn(x*210, y*210, z*210, seed+63)+.3*fbm((x, y, z), (55, 55, 55), seed+64, 3)
        thin = np.clip(ss(.0058, .0002, thick)*(.75+1.4*gr), 0, .92); col = col+(np.array((.47, .345, .215), F)*(1+.25*vn(x*60, y*700, z*700, seed+65))[:, None]-col)*thin[:, None]      # dust: the board shows between the grains
    elif kind == 'dough':
        ball = ss(TOP+.05, TOP+.075, z)*ss(.13, .11, np.hypot(x-.165, y-.004))
        crk = ss(.90, .99, 1-np.abs(fbm((x, y, z), (150, 150, 150), seed+53, 2))); col = np.array((.70, .60, .42), F)*(1+.10*mid+.05*fine-.28*crk+.15*vn(x*90, y*90, z*90, seed+54))[:, None]; h = .00018*fine-.0006*crk*(1-ball); ro = .74+.12*mid
        smooth = np.array((.76, .645, .445), F)*(1+.05*mid+.02*fine)[:, None]; dusty = ss(.1, .7, fbm((x, y, z), (30, 30, 30), seed+59, 4)); smooth = smooth+(np.array((.82, .76, .63), F)-smooth)*(dusty*.8)[:, None]; tr = tears(x, y, z)*ball; smooth = smooth+(np.array((.75, .63, .43), F)*(1+.18*vn(x*500, y*160, z*500, seed+66))[:, None]-smooth)*ss(.2, .8, tr)[:, None]
        fl_ = np.clip(ss(.45, .97, Nn[2])*(.70+1.0*ss(-.35, .5, fbm((x, y, z), (26, 26, 26), seed+67, 4)))+.9*ss(.55, .85, vn(x*700, y*700, z*700, seed+68)+.25*mid)*ss(0, .6, Nn[2]), 0, .93)*(1-.8*tr)
        smooth = smooth+(np.array((.83, .775, .655), F)*(1+.06*fine)[:, None]-smooth)*fl_[:, None]; col = col+(smooth-col)*ball[:, None]; ro = ro*(1-ball)+(.80+.16*fl_+.05*mid-.18*tr)*ball; h = h+ball*(.00022*speck*fl_+.00035*mid)
    else:
        col, h = wood(P, Nn, ax, p.seed+{'wood': 3, 'leg': 11, 'cleat': 23}[kind]+len(name), kind)
        if name == 'tcleat' or name == 'cleat': col = col*np.array((.72, .68, .66), F)
        if name == 'scraper': col = col*np.array((1.25, 1.2, 1.1), F)
        grey = col.mean(1, keepdims=True); big = fbm((x, y, z), (3.5, 6, 6), seed+55, 4)
        col = col+(grey*np.array((1.04, .99, .93), F)-col)*np.clip(.30+.5*big+.3*ss(.2, .9, Nn[2]), 0, .75)[:, None]      # old wood greys, unevenly
        col = col*(1+.22*big)[:, None]; ro = .70+.10*mid+.05*fine
        hand = np.clip(pol*(.8+.4*mid), 0, 1); col = col*(1-.17*hand)[:, None]*(1+np.array((.10, .0, -.08), F)*hand[:, None]); ro = ro-.34*hand; h = h*(1-.65*hand)
        oil = ss(.30, .65, fbm((x, y, z), (12, 16, 16), seed+56, 4))*(.6 if name.startswith('plank') or name == 'trough' else .25); col = col*(1-.18*oil)[:, None]; ro = ro-.14*oil
        dirt = np.clip(grm*(.75+.5*mid+.25*speck), 0, 1); col = col+(np.array((.075, .055, .038), F)-col)*(dirt*.62)[:, None]; ro = ro+(.93-ro)*dirt
        col = col*(1-.5*np.clip(cav*(1+.4*mid), 0, 1))[:, None]
        past = np.clip((dg*(1.0+.8*mid+.5*speck)-.30)*2.2, 0, 1); dc = np.array((.60, .49, .32), F)*(1+.12*mid+.06*fine)[:, None]; col = col+(dc-col)*(past*.85)[:, None]; ro = ro+(.72-ro)*past; h = h+.00030*past*(1+.5*mid)
        # flour: a soft veil, grains, and what stayed in every pore and check
        low = np.clip(-h/.0003, 0, 1); veil = np.clip(fl*(.9+.25*mid+.14*vn(x*110, y*110, z*110, seed+57))-.06, 0, 1); grain = ss(1.0-1.25*fl, 1.3-1.1*fl, vn(x*1300, y*1300, z*1300, seed+58)*.5+.5+.15*mid); k = np.clip(veil**1.35*.70+grain*.62+low*np.clip(fl*1.5+.08, 0, 1)*.75, 0, .96)
        col = col+(np.array((.74, .67, .54), F)*(1+.06*fine)[:, None]-col)*k[:, None]; ro = ro+(.92-ro)*k; h = h*(1-.6*ss(.5, .9, k))+.00016*grain+.00025*ss(.6, .95, k)
    return np.clip(col, 0, 1), h.astype(F), np.clip(ro, .25, 1).astype(F)

def bake(p, meshes, size, tag):
    "meshes: list of (name, kind, axis, V, Q, N, M). -> uv per corner for each, and colour, normal, roughness of one map"
    charts = []
    for mi, (name, kind, ax, V, Q, N, M) in enumerate(meshes):
        a, b, c, d = (V[Q[:, i]] for i in range(4)); fn = np.cross(c-a, d-b); axis = np.abs(fn).argmax(1); sgn = fn[np.arange(len(Q)), axis] > 0; cen = (a+c)/2
        inner = (trough_cav(*cen.T) < .01) if name == 'trough' else np.zeros(len(Q), bool); key = axis*4+sgn*2+inner
        for k in np.unique(key):
            f = np.nonzero(key == k)[0]; ax_ = int(k)//4; o = [i for i in range(3) if i != ax_]
            if not sgn[f[0]]: o = o[::-1]
            if ax_ == 1: o = o[::-1]
            uv = V[Q[f]][..., o]; lo = uv.reshape(-1, 2).min(0); ext = uv.reshape(-1, 2).max(0)-lo; charts.append([mi, f, uv-lo, ext, o, lo])
    pad = max(4, size//700); charts.sort(key=lambda c: -c[3][1]); scale = math.sqrt(size*size/sum((c[3][0]+.01)*(c[3][1]+.01) for c in charts))*1.05
    while True:
        x = y = row = 0; pos = []; ok = True
        for c in charts:
            w, h_ = int(c[3][0]*scale)+2*pad+2, int(c[3][1]*scale)+2*pad+2
            if w > size: ok = False; break
            if x+w > size: x = 0; y += row; row = 0
            pos.append((x+pad, y+pad)); x += w; row = max(row, h_)
        if ok and y+row <= size: break
        scale *= .96
    log(tag, 'map', size, 'one texel is', round(1000/scale, 3), 'mm')
    P = np.zeros((size*size, 3), F); own = np.full(size*size, -1, np.int8); MM = np.zeros((size*size, 7), np.uint8); NN = np.zeros((size*size, 3), np.int8); UV = [np.zeros((len(m[4]), 4, 2), F) for m in meshes]
    for (mi, f, uv, ext, o, lo), (px, py) in zip(charts, pos):
        name, kind, ax, V, Q, N, M = meshes[mi]; t = uv*F(scale)+np.array((px, py), F); UV[mi][f] = t/size
        for tri in ((0, 1, 2), (0, 2, 3)):
            T = t[:, tri]; edge = np.maximum(np.abs(T[:, 1]-T[:, 0]).max(1), np.maximum(np.abs(T[:, 2]-T[:, 0]).max(1), np.abs(T[:, 2]-T[:, 1]).max(1))); sub = np.clip(np.ceil(edge*1.25).astype(int), 1, 14)
            for s in np.unique(sub):
                g = np.nonzero(sub == s)[0]; bc = np.array([(i/s, j/s, 1-(i+j)/s) for i in range(s+1) for j in range(s+1-i)], F)
                for ch in range(0, len(g), max(1, 400000//len(bc))):
                    gg = g[ch:ch+max(1, 400000//len(bc))]; vid = Q[f[gg]][:, tri]; q = np.einsum('kc,fcd->fkd', bc, T[gg]).reshape(-1, 2); at_ = np.clip(q[:, 1].astype(np.int64), 0, size-1)*size+np.clip(q[:, 0].astype(np.int64), 0, size-1)
                    P[at_] = np.einsum('kc,fcd->fkd', bc, V[vid]).reshape(-1, 3); MM[at_] = (np.clip(np.einsum('kc,fcd->fkd', bc, M[vid]), 0, 1)*255+.5).reshape(-1, 7); NN[at_] = (np.einsum('kc,fcd->fkd', bc, N[vid])*127).reshape(-1, 3); own[at_] = mi
    log(tag, 'laid out')
    col = np.zeros((size*size, 3), np.uint8); hm = np.zeros(size*size, F); ro = np.zeros(size*size, np.uint8)
    for mi, (name, kind, ax, *_r) in enumerate(meshes):
        J = np.nonzero(own == mi)[0]
        for ch in range(0, len(J), 1500000):
            j = J[ch:ch+1500000]; nn = NN[j].T.astype(F)/127; c, h, r = shade(p, P[j].T, nn, MM[j].astype(F)/255, name, kind, ax); col[j] = c*255+.5; hm[j] = h; ro[j] = r*255+.5
        log(tag, name, len(J)//1000, 'k texels')
    del P, MM, NN
    col = col.reshape(size, size, 3); hm = hm.reshape(size, size); ro = ro.reshape(size, size); have = own.reshape(size, size) >= 0
    for it in range(pad):
        new = np.zeros_like(have)
        for sh_, axis in ((1, 0), (-1, 0), (1, 1), (-1, 1)):
            k = ~have & ~new & np.roll(have, sh_, axis); i, j = np.nonzero(k); si = (i-sh_) % size if axis == 0 else i; sj = (j-sh_) % size if axis == 1 else j; col[i, j] = col[si, sj]; hm[i, j] = hm[si, sj]; ro[i, j] = ro[si, sj]; new |= k
        have |= new
    d = 1/scale; gx = np.zeros_like(hm); gy = np.zeros_like(hm); gx[:, 1:-1] = (hm[:, 2:]-hm[:, :-2])/F(2*d); gy[1:-1] = (hm[2:]-hm[:-2])/F(2*d)
    gx = np.clip(gx, -1.2, 1.2); gy = np.clip(gy, -1.2, 1.2); l = 1/np.sqrt(gx*gx+gy*gy+1); nm = np.empty((size, size, 3), np.uint8); nm[..., 0] = (-gx*l*.5+.5)*255; nm[..., 1] = (-gy*l*.5+.5)*255; nm[..., 2] = (l*.5+.5)*255
    orm = np.empty((size, size, 3), np.uint8); orm[..., 0] = 255; orm[..., 1] = ro; orm[..., 2] = 0
    return UV, col, nm, orm

# ---------------------------------------------------------------- Blender
def save(a, path, q=92):
    import bpy; h, w = a.shape[:2]; im = bpy.data.images.new('t', w, h, alpha=False); b = np.ones((h, w, 4), F); b[..., :3] = a.astype(F)/255; im.pixels.foreach_set(b.ravel()); del b; im.filepath_raw = path; im.file_format = 'JPEG'; im.save(filepath=path, quality=q); bpy.data.images.remove(im)
def run_knead(what, out):
    import bpy
    from mathutils import Vector as Vc
    os.makedirs(out, exist_ok=True); global FVAR
    w = what.split('_'); mode = w[1]; var = w[2] if mode == 'try' else KNEAD_BEST; p = Piece(var); full = mode not in ('try', 'flour'); FVAR = w[2] if mode == 'flour' else KNEAD_FLOUR
    scans = os.environ.get('PROPS_SCANS', '/tmp/scans'); SCAN['planks'] = load(scans+'/weathered_brown_planks/diff.jpg'); SCAN['planks2'] = load(scans+'/wood_planks/diff.jpg')
    bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; groups = {}
    for name, sdf, lo, hi, vox, tag, ax, kind in parts_knead(p, True):
        V, Q = nets(sdf, lo, hi, vox)
        if not len(Q): log('EMPTY', name); continue
        N = vnormals(V, Q); groups.setdefault(tag, []).append((name, kind, ax, V, Q, N, masks(p, name, kind, V, N))); log('form', name, len(Q)*2//1000, 'k triangles')
    objs = []; total = 0
    for tag, ms in groups.items():
        size = {'trough': 8192, 'table': 8192, 'flour': 4096}[tag]//(1 if full else 2); UV, col, nm, orm = bake(p, ms, size, tag)
        for s, a, q in (('c', col, 93), ('n', nm, 95), ('r', orm, 88)): save(a, f'{out}/{tag}_{s}.jpg', q)
        del col, nm, orm
        m = bpy.data.materials.new('M_'+tag); m.use_nodes = True; n = m.node_tree.nodes; Lk = m.node_tree.links.new; b = n['Principled BSDF']
        def img(s, nc):
            t = n.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(f'{out}/{tag}_{s}.jpg')
            if nc: t.image.colorspace_settings.name = 'Non-Color'
            return t
        Lk(img('c', 0).outputs[0], b.inputs['Base Color']); nn = n.new('ShaderNodeNormalMap'); Lk(img('n', 1).outputs[0], nn.inputs['Color']); Lk(nn.outputs[0], b.inputs['Normal']); sp = n.new('ShaderNodeSeparateColor'); Lk(img('r', 1).outputs[0], sp.inputs[0]); Lk(sp.outputs['Green'], b.inputs['Roughness'])
        for (name, kind, ax, V, Q, N, M), uv in zip(ms, UV):
            me = bpy.data.meshes.new(name); me.vertices.add(len(V)); me.vertices.foreach_set('co', V.ravel()); me.loops.add(Q.size); me.polygons.add(len(Q)); me.loops.foreach_set('vertex_index', Q.astype(np.int32).ravel()); me.polygons.foreach_set('loop_start', np.arange(0, Q.size, 4, dtype=np.int32)); me.update(calc_edges=True)
            l = me.uv_layers.new(name='UVMap'); l.data.foreach_set('uv', uv.astype(F).ravel()); me.materials.append(m); me.polygons.foreach_set('use_smooth', np.full(len(Q), True)); me.update(); o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); objs.append(o); total += len(Q)*2
    del groups; log('ALL', total, 'triangles')
    if mode == 'glb':
        bpy.ops.object.select_all(action='DESELECT')
        for o in objs: o.select_set(True)
        bpy.context.view_layer.objects.active = objs[0]; bpy.ops.object.join(); bpy.context.object.name = 'kneading_trough_table'
        g = out+'/kneading_trough.glb'; bpy.ops.export_scene.gltf(filepath=g, export_format='GLB', export_image_format='AUTO', use_selection=True); b = open(g, 'rb').read(); os.remove(g)
        for i in range(0, len(b), 90_000_000): open(f'{g}.{i//90_000_000:02d}', 'wb').write(b[i:i+90_000_000])
        open(out+'/build.txt', 'w').write(f'triangles {total}\nglb bytes {len(b)}\nmaps 8192 8192 4096\n'); log('GLB', len(b)//1000000, 'MB')
    # daylight: one sun, open sky, beaten earth (the same light as for the mooring post)
    bpy.ops.mesh.primitive_plane_add(size=40); fl = bpy.context.object; m = bpy.data.materials.new('floor'); m.use_nodes = True; n = m.node_tree.nodes; Lk = m.node_tree.links.new; b = n['Principled BSDF']; b.inputs['Roughness'].default_value = .95; fl.data.materials.append(m)
    if os.path.exists(scans+'/clay_floor_001/diff.jpg'):
        tc = n.new('ShaderNodeTexCoord'); mp = n.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (.55,)*3; t = n.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(scans+'/clay_floor_001/diff.jpg'); Lk(tc.outputs['Object'], mp.inputs[0]); Lk(mp.outputs[0], t.inputs[0]); hs = n.new('ShaderNodeHueSaturation'); hs.inputs['Saturation'].default_value = .45; hs.inputs['Value'].default_value = 1.25; Lk(t.outputs[0], hs.inputs['Color']); Lk(hs.outputs[0], b.inputs['Base Color'])
    else: b.inputs['Base Color'].default_value = (.25, .20, .15, 1)
    l = bpy.data.lights.new('s', 'SUN'); l.energy = 3.6; l.angle = .012; l.color = (1, .94, .85); o = bpy.data.objects.new('s', l); sc.collection.objects.link(o); o.rotation_euler = Vc((-.62, -.60, .72)).to_track_quat('Z', 'Y').to_euler()
    wo = bpy.data.worlds.new('w'); sc.world = wo; wo.use_nodes = True; t_ = wo.node_tree; g = t_.nodes['Background']; g.inputs[1].default_value = .75; tc = t_.nodes.new('ShaderNodeTexCoord'); sx = t_.nodes.new('ShaderNodeSeparateXYZ'); mr = t_.nodes.new('ShaderNodeMapRange'); cr = t_.nodes.new('ShaderNodeValToRGB'); mr.inputs['From Min'].default_value = -1; e = cr.color_ramp.elements; e[0].position = 0; e[0].color = (.25, .22, .18, 1); e[1].position = 1; e[1].color = (.24, .42, .80, 1)
    for at_, c_ in ((.48, (.35, .32, .27, 1)), (.52, (.80, .87, .97, 1))): e.new(at_).color = c_
    for a_, q in ((tc.outputs['Generated'], sx.inputs[0]), (sx.outputs['Z'], mr.inputs['Value']), (mr.outputs[0], cr.inputs[0]), (cr.outputs[0], g.inputs[0])): t_.links.new(a_, q)
    r = sc.render; r.engine = 'CYCLES'; sc.cycles.samples = 96 if full else 40; sc.cycles.use_denoising = True; sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'; r.threads_mode = 'FIXED'; r.threads = 4
    cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co; cam.clip_start = .01
    C = dict(whole=(18, 20, (0, 0, .45), 3.0, 40), one=(32, 36, (.12, 0, .70), 1.05, 46), inside=(-8, 58, (.10, 0, .70), .95, 46), end=(68, 24, (.52, 0, .74), .75, 46), under=(-35, 8, (-.30, 0, .42), 1.6, 46), top=(0, 82, (0, 0, .70), 1.9, 46),
             near_rim=(5, 34, (.04, -.21, .80), .32, 50), near_dough=(-25, 55, (.28, .03, .70), .36, 50), near_table=(-38, 40, (-.62, -.22, .64), .34, 50), near_leg=(38, 16, (.68, -.22, .56), .36, 50), near_end=(76, 20, (.55, .02, .77), .32, 50))
    views = ['one', 'inside', 'near_dough'] if mode == 'flour' else ['whole', 'one'] if mode == 'try' else [what[len('knead_pic_'):]] if mode == 'pic' else ['one']
    for v in views:
        az, el, t, dist, fov = C[v]; az, el = math.radians(az), math.radians(el); d = Vc((math.sin(az)*math.cos(el), -math.cos(az)*math.cos(el), math.sin(el))); co.location = Vc(t)+d*dist; co.rotation_euler = d.to_track_quat('Z', 'Y').to_euler(); cam.angle = math.radians(fov)
        r.resolution_x = r.resolution_y = 1600 if full else 1000; r.image_settings.file_format = 'JPEG'; r.image_settings.quality = 94; r.filepath = f'{out}/{what}_{v}.jpg'; bpy.ops.render.render(write_still=True); log('PICTURE', v)
    for f in os.listdir(out):                          # only pictures and the model leave the machine
        if f.endswith(('_c.jpg', '_n.jpg', '_r.jpg')): os.remove(os.path.join(out, f))
KNEAD_BEST = 'a'
KNEAD_FLOUR = 'a'
if __name__ == '__main__': run_knead(sys.argv[1], sys.argv[2])
