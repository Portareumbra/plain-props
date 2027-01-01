"""shape.py <genes.json> <out folder> <scans folder> : a clay transport amphora. All forms and maps are counted here with numpy; scene.py makes meshes and pictures.
Metres, z up, the toe at z = 0. surface() is one function of a point on the clay, used for the mesh and for the maps (in strips, so 8k fits)."""
import sys, os, json, math, time, multiprocessing, numpy as np
from PIL import Image
G = json.load(open(sys.argv[1])); OUT = sys.argv[2]; SC = sys.argv[3]; T0 = time.time(); os.makedirs(OUT+'/tex', exist_ok=True)
TS = int(G['ts']); F = np.float32; pi, tau = math.pi, 2*math.pi; RG = np.random.default_rng(int(G['seed']))
def log(*a): print(f'[{time.time()-T0:5.0f}s]', *a, flush=True)
def ss(x, a, b): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)
def adiff(a, b): return (a-b+pi) % tau-pi
TAB = np.random.default_rng(7).random(1 << 16).astype(F)
def noise(p, freq, seed=0):
    "value noise in space, about -1..1; p (..., 3) metres, freq cells a metre"
    q = p*F(freq)+F(17.31); i = np.floor(q).astype(np.int32); f = q-i; f = f*f*(3-2*f); x, y, z = i[..., 0], i[..., 1], i[..., 2]; fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]
    def h(a, b, c): return TAB[(a*15731+b*789221+c*1376312589+(seed+int(G['seed']))*6151) & 65535]
    x0 = h(x, y, z)*(1-fx)+h(x+1, y, z)*fx; x1 = h(x, y+1, z)*(1-fx)+h(x+1, y+1, z)*fx; x2 = h(x, y, z+1)*(1-fx)+h(x+1, y, z+1)*fx; x3 = h(x, y+1, z+1)*(1-fx)+h(x+1, y+1, z+1)*fx
    return (((x0*(1-fy)+x1*fy)*(1-fz)+(x2*(1-fy)+x3*fy)*fz)*2-1).astype(F)
def img(path): a = np.asarray(Image.open(SC+'/'+path)); a = a.astype(F)/(65535 if a.dtype != np.uint8 else 255); return a
CC = img('Clay005/Clay005_2K-JPG_Color.jpg')[..., :3]; CC = np.dot(CC, np.array([.3, .6, .1], F)); CC = CC/CC.mean()
CD = img('Clay005/Clay005_2K-JPG_Displacement.jpg'); CD = CD if CD.ndim == 2 else CD[..., 0]; CD = (CD-CD.mean())/(CD.std()+1e-6)
def triplanar(A, p, n, tile):
    w = np.abs(n)**4; w /= w.sum(-1, keepdims=True); N = A.shape[0]; out = 0
    for k, (a, b) in enumerate(((1, 2), (0, 2), (0, 1))):
        x = (p[..., a]/tile+k*.37) % 1*N; y = (p[..., b]/tile+k*.61) % 1*N; i = x.astype(np.int32); j = y.astype(np.int32); fx = (x-i).astype(F); fy = (y-j).astype(F); i %= N; j %= N; i1 = (i+1) % N; j1 = (j+1) % N
        out = out+w[..., k]*((A[j, i]*(1-fx)+A[j, i1]*fx)*(1-fy)+(A[j1, i]*(1-fx)+A[j1, i1]*fx)*fy)
    return out
# ---------------------------------------------------------------- the form
H, RB, BZ, RN, ZN, RL, RT, WALL = G['H'], G['rb'], G['bz'], G['rn'], G['zn'], G['rl'], G['rt'], .011
def catmull(P, n=24):
    P = np.array(P, float); P = np.vstack([2*P[0]-P[1], P, 2*P[-1]-P[-2]]); t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = [.5*((2*b)+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3) for a, b, c, d in zip(P[:-3], P[1:-2], P[2:-1], P[3:])]
    return np.vstack(out+[P[-2:-1]])
def resample(P, n): d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, d[-1], n); return np.stack([np.interp(t, d, P[:, i]) for i in range(P.shape[1])], 1)
zn = ZN*H; bz = BZ*H; sh = G['sh']
body = catmull([(RT*.9, .004), (RT*1.08, .022), (RT*.82, .048), (RB*.46, .17*H), (RB*.80, (.17*H+bz)/2+.01), (RB*.97, bz-.05*H), (RB, bz), (RB*(.80+.17*sh), bz+(zn-bz)*.52), (RB*(.46+.22*sh), bz+(zn-bz)*.84), (RN*1.10, zn+.012), (RN*.97, zn+(H-zn)*.34), (RN, H-.052), (RL*.95, H-.036), (RL*1.04, H-.018), (RL, H-.005)])
O = resample(np.vstack([[(0, .001), (RT*.5, 0)], body]), 700); O[:, 0] = np.maximum(O[:, 0], 0)
rim_i = RN-WALL
e = np.linspace(0, pi, 14)[1:-1]; lc = (RL+rim_i)/2; lh = (RL-rim_i)/2; lip = np.stack([lc+np.cos(e)*lh, H-.005+np.sin(e)*.008], 1)
T = np.gradient(O, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); I = O-np.stack([T[:, 1], -T[:, 0]], 1)*WALL
k = (O[:, 1] > .075) & (O[:, 1] < H-.06) & (I[:, 0] > .006); I = I[k][::-1]
I = np.vstack([(rim_i, H-.005), (rim_i+.001, H-.03), (rim_i, H-.055), I, (.004, I[-1][1]-.012), (0, I[-1][1]-.014)])
O = resample(np.vstack([O, lip[:6]]), 800); I = resample(np.vstack([lip[6:], I]), 500)
PROF = np.vstack([O, I]); S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(PROF, axis=0), axis=1))]; SO = S[len(O)-1]; SE = S[-1]; SM = SO+.12   # lip, neck inside get detail
def s_of_v(v): return np.interp(v, [0, .80, .90, 1], [0, SO, SM, SE])
def prof(s):
    r = np.interp(s, S, PROF[:, 0]); z = np.interp(s, S, PROF[:, 1]); d = .0015; dr = np.interp(s+d, S, PROF[:, 0])-np.interp(s-d, S, PROF[:, 0]); dz = np.interp(s+d, S, PROF[:, 1])-np.interp(s-d, S, PROF[:, 1]); l = np.hypot(dr, dz)+1e-9
    return r, z, dz/l, -dr/l                                      # radius, height, normal (radial, up)
oz = np.maximum.accumulate(O[:, 1]); 
def r_out(z): return np.interp(z, oz, O[:, 0])
LEAN = RG.uniform(-1, 1, 2)*G['crook']*.012; OV = RG.uniform(0, 6)
def shell(th, r, z, nr, nz):
    "undisplaced point and normal, oval and a little crooked"
    ov = 1+G['crook']*.022*np.sin(2*th+OV+z*5)+G['crook']*.010*np.sin(3*th+z*13)
    t = z/H; lx = LEAN[0]*t*t; ly = LEAN[1]*np.sin(pi*t)
    c, s = np.cos(th), np.sin(th); p = np.stack([r*ov*c+lx, r*ov*s+ly, z*(1+G['crook']*.012*np.sin(th+OV)*ss(z, H*.7, H))], -1); n = np.stack([nr*c, nr*s, nz*np.ones_like(c)], -1)
    return p.astype(F), n.astype(F)
# ---- places of the events
CAM = -pi/2+.52                                                     # the side the pictures see
HAND = [RG.uniform(-.05, .05), pi+RG.uniform(-.07, .07)]
HZ = [(H-.062, bz+(zn-bz)*.66), (H-.068, bz+(zn-bz)*.62+RG.uniform(-.012, .012))]
def at(th, z, off=0): r = r_out(z)+off; return np.array([r*math.cos(th), r*math.sin(th), z], F)
chips = []
for _ in range(int(round(G['damage']*9))):
    w = RG.random(); th = CAM+RG.normal(0, .9)
    if w < .34: chips.append((at(th, H-.006, .004), RG.uniform(.008, .017)*(.6+G['damage'])))
    elif w < .55: chips.append((at(th, .018), RG.uniform(.012, .022)))
    else:
        c, R = at(th, RG.uniform(.12, zn)), RG.uniform(.009, .028)*(.5+G['damage'])
        if all(np.linalg.norm(c-at(h, zz)) > R+.045 for h, pair in zip(HAND, HZ) for zz in pair): chips.append((c, R))
if G['damage'] > .45: chips.append((at(CAM-.25+RG.uniform(-.2, .2), H+.002, .006), .022*(.5+G['damage'])))
cracks = [(CAM+RG.normal(0, .7), RG.uniform(.25, .75)*H, RG.uniform(.06, .19), RG.uniform(-.7, .7)) for _ in range(int(G['damage']*3+G['age']*1.2))]
drips = [(CAM+RG.normal(0, 1.1), H-.006-RG.uniform(0, .03), RG.uniform(.05, .36)*(.5+G['oil']), RG.uniform(.0022, .0085)) for _ in range(int(round(G['oil']*7)))]
dimples = []
for th, (z1, z2) in zip(HAND, HZ):
    for z, sg in ((z1, 1), (z2, -1)):
        for m in range(3): dimples.append((at(th+(m-1)*.022/max(r_out(z), .05)*1.4+RG.normal(0, .02), z-sg*.031+RG.normal(0, .003)), RG.uniform(.008, .011), RG.uniform(.0018, .0028)))
barn = []
for _ in range(int(G['salt']**1.6*170)):
    th = G['saltdir']+RG.normal(0, .55); z = abs(RG.normal(.06, .16)) % (H*.75)+.025
    if barn and RG.random() < .6: c = barn[-1][0]; th = math.atan2(c[1], c[0])+RG.normal(0, .08); z = float(np.clip(c[2]+RG.normal(0, .012), .02, H*.8))
    barn.append((at(th, z), float(RG.uniform(.0028, .0072))))
bands = [(bz-.055+RG.uniform(-.015, .015), RG.uniform(-.06, .06)), (zn+.005+RG.uniform(-.015, .02), RG.uniform(-.04, .04))]
def near(p, c, R):
    m = (np.abs(p[..., 0]-c[0]) < R) & (np.abs(p[..., 1]-c[1]) < R) & (np.abs(p[..., 2]-c[2]) < R)
    return np.nonzero(m) if m.any() else None
def surface(p, n, inner, maps):
    "d = depth for the mesh; with maps also h (fine height), colour, roughness"
    z = p[..., 2]; th = np.arctan2(p[..., 1], p[..., 0]); out = (1-inner).astype(F)
    n1 = noise(p, 9, 1); n2 = noise(p, 33, 2)
    # throwing rings: an irregular spiral of finger furrows
    y = z/G['pitch']+th/tau+.55*noise(p, 7, 3)+.18*noise(p, 22, 4); ring = np.abs((y % 1)*2-1)**.75-.5
    d = ring*G['rings']*.48*np.clip(.65+1.3*noise(p, 6, 5)+.8*noise(p, 21, 74), .0, 1.6)*(1+.9*inner)*ss(z, .03, .07)
    y2 = z/(G['pitch']*.31)+th/tau*2+.5*noise(p, 30, 6); d += .00022*np.sin(y2*tau)*np.clip(noise(p, 11, 7)+.3, 0, 1)
    d += .0019*n1+.00065*n2+.00022*noise(p, 90, 8)
    for c, R, dep in dimples:
        i = near(p, c, R*1.4)
        if i: q = p[i]-c; w = np.sqrt((q*q).sum(1))/R; d[i] -= dep*np.clip(1-w*w, 0, 1)**1.3*out[i]
    raw = np.zeros(z.shape, F)
    for m, (c, R) in enumerate(chips):
        i = near(p, c, R*1.7)
        if i:
            q = (p[i]-c)*np.array([1, 1, 1.35], F); pi_ = p[i]; w = np.sqrt((q*q).sum(1))/R*(1+.34*noise(pi_, 70, 20+m)+.12*noise(pi_, 190, 40+m)); k = np.clip((1-w)*6, 0, 1)
            d[i] -= k*(.35+.65*np.clip(1-w*w, 0, 1))*R*(.30-.18*ss(c[2], H-.04, H-.015))*(1+.3*noise(pi_, 120, 60+m)); raw[i] = np.maximum(raw[i], k)
    crack = np.zeros(z.shape, F)
    for m, (ct, cz, L, slant) in enumerate(cracks):
        s = (z-cz)/L+.5; x = adiff(th, ct+slant*(z-cz)*3)*np.hypot(p[..., 0], p[..., 1])+.005*noise(p, 45, 80+m)+.0018*noise(p, 160, 90+m)
        k = np.clip(1-np.abs(x)/(.00095*np.clip(np.sin(pi*np.clip(s, 0, 1)), 0, 1)+1e-7), 0, 1)*((s > 0) & (s < 1))*out; crack = np.maximum(crack, k)
    d -= .0009*crack
    # salt: a crust on the side that lay down, thicker low, with old shells
    side = ss(np.cos(adiff(th, G['saltdir']))+.45*noise(p, 13, 9)+.25*noise(p, 41, 10), .25, .95)
    tide = ss(-(z-H*(.25+.6*G['salt']))+.05*noise(p, 16, 11), -.04, .06)
    salt = np.clip(side*(.35+.65*tide)*G['salt']*1.5, 0, 1)*out*(1-raw)
    grain = noise(p, 230, 12); lumps = np.clip(noise(p, 75, 13)+noise(p, 140, 14)*.6+salt*1.3-1.05, 0, 1)
    d += salt*(lumps*.0022+.0003*np.clip(noise(p, 310, 15), 0, 1))
    shell_ = np.zeros(z.shape, F); hole = np.zeros(z.shape, F)
    for m, (c, R) in enumerate(barn):
        i = near(p, c, R*1.3)
        if i:
            q = p[i]-c; w = np.sqrt((q*q).sum(1))/R*(1+.22*noise(p[i], 280, 100)); cone = np.clip(1-np.abs(w-.52)/.48, 0, 1)
            d[i] += (cone**.7*R*.34*(1+.18*np.sin(np.arctan2(q[:, 2], q[:, 0]+q[:, 1])*9+m)))*out[i]; shell_[i] = np.maximum(shell_[i], np.clip((1.05-w)*5, 0, 1)*out[i]); hole[i] = np.maximum(hole[i], np.clip((.34-w)*7, 0, 1)*out[i])
    # rope: two bands rubbed pale, with the lay of the fibres
    rope = np.zeros(z.shape, F); fib = noise(np.stack([p[..., 0], p[..., 1], z*5+p[..., 0]*2], -1), 190, 16)
    for m, (hz, tilt) in enumerate(bands):
        dz = z-hz-tilt*np.cos(th-CAM)-.004*noise(p, 25, 17+m)
        w = np.exp(-(dz/.0085)**2)+.6*np.exp(-((dz-.019-.006*noise(p, 9, 19+m))/.005)**2)
        rope = np.maximum(rope, np.clip(w*np.clip(.65+1.2*noise(p, 14, 23+m), 0, 1), 0, 1)*G['scuff']*out)
    d -= .00085*rope
    if not maps: return d
    base = np.array(G['color'], F); scan = triplanar(CC, p, n, F(.30)); fine = triplanar(CD, p, n, F(.16))
    col = (base*.72+base.mean()*.28+np.array([.012, .012, .01], F))*(1+(scan-1)*1.5)[..., None]
    fire = ss(noise(p, 6.5, 24)+.35*noise(p, 19, 25), .18, .75)[..., None]; col = col*(1-fire*.36)+fire*np.array([.012, .012, .014], F)*1
    warm = ss(noise(p, 8, 26), .1, .8)[..., None]; col = col*(1+warm*np.array([.17, .03, -.08], F))
    col *= (1+.13*noise(p, 60, 27)+.07*noise(p, 200, 28)+.035*ring+.12*noise(p, 17, 75))[..., None]
    def mix(c, k): col[...] += (np.asarray(c, F)-col)*np.clip(k, 0, 1)[..., None]
    rough = .74+.07*noise(p, 40, 29)
    h = fine*.00007+.00006*noise(p, 420, 30)+.00011*noise(p, 150, 31)
    grit = np.clip((noise(p, 330, 32)-.63)*5, 0, 1); mix((.50, .42, .32), grit*.6); h += grit*.00025
    dark = np.clip((noise(p, 280, 33)-.68)*5, 0, 1); mix((.09, .06, .045), dark*.7); h -= dark*.0002
    pit = np.clip((noise(p, 120, 34)-.62)*4, 0, 1)*(.4+G['age']); mix(col*.55, pit*.7); h -= pit*.0006
    # slip: a pale wash over the upper part, dipped by hand
    if G['slip'] > 0:
        sl = ss(z+.035*noise(p, 12, 35)+.018*noise(p, 40, 36), bz-.01, bz+.012)*out; mix((.66, .55, .38), sl*G['slip']*np.clip(.85+.5*noise(p, 30, 37)-G['age']*.35*(noise(p, 55, 38)+.6), 0, 1))
    if G['paint'] > 0:
        for m, hz in enumerate((zn-.012, bz+.045)):
            k = ss(-np.abs(z-hz-.003*noise(p, 15, 39+m))+(.0065 if m else .0045), -.0012, .0012)*out; mix((.16, .045, .028), k*G['paint']*np.clip(.75+noise(p, 45, 41)-G['age']*.5*np.clip(noise(p, 80, 42)+.4, 0, 1), 0, 1))
    # hands and age: grey film, ground dirt
    blot = ss(noise(p, 27, 65)+.5*noise(p, 95, 66), .25, 1.0); mix(col*np.array([.74, .70, .68], F), blot*(.35+.4*G['age']))
    bloom = ss(noise(p, 11, 67)+.6*noise(p, 48, 68)+.3*noise(p, 170, 69), .35, 1.1); mix(col*.6+np.array([.20, .17, .13], F), bloom*(.2+.5*G['age']))
    film = ss(noise(p, 17, 43)+.4*noise(p, 70, 44), -.2, .9)*G['age']; mix(col*.72+np.array([.05, .045, .035], F), film*.75)
    low = ss(-z+.035*noise(p, 30, 45), -.14, -.01)*out; mix((.12, .09, .062), low*(.35+.45*G['age']))
    gr = np.clip(-ring*2, 0, 1); mix((.17, .12, .08), gr*G['age']*.45*np.clip(.6+noise(p, 25, 46), 0, 1))
    oil = np.zeros(z.shape, F)
    for m, (ct, top, L, w) in enumerate(drips):
        t = (top-z)/L; x = adiff(th, ct+.10*noise(p, 11, 110+m)*np.clip(t, 0, 1)+.035*noise(p, 38, 130+m))*np.hypot(p[..., 0], p[..., 1]); wz = w*np.clip(1-t, 0, 1)**.45*(1+.5*noise(p, 55, 150))
        core = ss(-np.abs(x)+wz, -.002, .002)*((t > 0) & (t < 1)); bead = np.exp(-((t-.97)*L/(w*.8))**2)*ss(-np.abs(x)+w*.75, -.002, .002)
        oil = np.maximum(oil, np.maximum(core*(.65+.35*np.clip(np.abs(x)/(wz+1e-6), 0, 1)), bead))
    halo = ss(noise(p, 14, 47)+.3*noise(p, 50, 48), .05, .7)*ss(z, bz, H)*ss(G['oil'], .2, 1)
    oil = np.clip(oil*(.65+G['oil']*.35)+halo*.4, 0, 1)*out
    oil = oil*np.clip(.72+.9*noise(p, 24, 151)+.5*noise(p, 90, 152), .15, 1); mix(col*np.array([.44, .37, .26], F), oil*.9); rough = rough-oil*.40
    mix(col*1.22+np.array([.06, .05, .035], F), rope*(.75+.3*fib)); rough = rough+rope*.1; h += rope*fib*.00045
    # pitch round the mouth
    pitch = ss(z+.006*noise(p, 60, 49)+.012*np.clip(noise(p, 22, 50), 0, 1), H-.019, H-.015) if G['seal'] < 2 else ss(z+.02*noise(p, 45, 49)-.012, H-.012, H-.008)*.8
    pitch = pitch*ss(-np.hypot(p[..., 0]-LEAN[0], p[..., 1]), -RL-.007, -RL-.002)*np.clip(.9+.5*noise(p, 45, 77), 0, 1)
    pitch = np.maximum(pitch, inner*ss(noise(p, 25, 51), -.1, .3)*.9); mix((.018, .014, .011), pitch*.96); rough = rough-pitch*.42; h += pitch*.0002*noise(p, 90, 52)
    mix((.045, .022, .012), crack*.9); h -= crack*.0011
    core_ = col.copy(); core_[...] = (base*.5+np.array([.20, .16, .125], F)); core_ *= (1+.25*noise(p, 180, 53)+.15*noise(p, 500, 54))[..., None]
    mid = ss(noise(p, 28, 55), .0, .5)[..., None]; core_ = core_*(1-mid*.25)
    core_ *= (1-G['age']*.28); col += (core_-col)*raw[..., None]; rough = np.maximum(rough, raw*.9); h += raw*(.0006*noise(p, 130, 56)+.0004*noise(p, 380, 57))
    wet = salt*np.clip(.25+.55*noise(p, 45, 58)+.5*noise(p, 150, 59)+lumps*.9, 0, 1); mix((.64, .60, .50), wet*.88)
    edge = np.clip(1-np.abs(side*tide-.42)*7, 0, 1)*np.clip(noise(p, 100, 60)+.4, 0, 1)*G['salt']*out; mix((.76, .73, .64), edge*.75)
    mix((.20, .21, .11), salt*ss(noise(p, 21, 61)+.4*noise(p, 120, 62), .35, .8)*ss(-z, -H*.42, -H*.12)*.75)
    mix(np.array([.70, .66, .55], F)*(1+.18*noise(p, 400, 63))[..., None], shell_*.93); mix((.13, .10, .07), hole*.9)
    rough = np.where(salt+shell_ > .25, np.maximum(rough, .82), rough); h += salt*(grain*.00025+.0002*noise(p, 520, 64))
    return d, h, np.clip(col, 0, 1), np.clip(rough, .18, 1)
def save(name, a): Image.fromarray((np.clip(a[::-1], 0, 1)*255+.5).astype(np.uint8)).save(f'{OUT}/tex/{name}.png', compress_level=1)
# ---------------------------------------------------------------- maps of the wall, in strips
def run_strip(a): return WORK(a)
def maps(name, w, hgt, point, strip=256):
    "point(rows v 0..1, cols u 0..1) -> position, normal, inner flag, metres a texel in u and v, stamp height or None"
    C = np.zeros((hgt, w, 3), np.uint8); N = np.zeros((hgt, w, 3), np.uint8); R = np.zeros((hgt, w), np.uint8); u = (np.arange(w)+.5)/w
    def work(a):
        b = min(hgt, a+strip); j = np.arange(a-1, b+1); v = np.clip((j+.5)/hgt, 0, 1); p, n, inner, du, dv, extra = point(v, u)
        d, h, col, rough = surface(p, n, inner, True)
        if extra is not None: h = h+extra[0]; col *= extra[1][..., None]
        gu = (np.roll(h, -1, 1)-np.roll(h, 1, 1))/(2*du); gv = np.zeros_like(h); gv[1:-1] = (h[2:]-h[:-2])/(2*dv[1:-1])
        nm = np.stack([-gu, -gv, np.ones_like(h)], -1); nm /= np.linalg.norm(nm, axis=-1, keepdims=True)
        return a, b, (col[1:-1]*255+.5).astype(np.uint8), ((nm[1:-1]*.5+.5)*255+.5).astype(np.uint8), (rough[1:-1]*255+.5).astype(np.uint8)
    global WORK
    WORK = work
    if os.name == 'posix': pool = multiprocessing.get_context('fork').Pool(4); done = pool.imap_unordered(run_strip, range(0, hgt, strip))
    else: pool = None; done = map(run_strip, range(0, hgt, strip))
    for a, b, c, nm, ro in done: C[a:b] = c; N[a:b] = nm; R[a:b] = ro
    if pool: pool.close(); pool.join()
    for s, x in (('c', C), ('n', N), ('r', R)): Image.fromarray(x[::-1]).save(f'{OUT}/tex/{name}_{s}.png', compress_level=1)
def wall_point(v, u):
    s = s_of_v(v); r, z, nr, nz = prof(s); th = u*tau; p, n = shell(th[None], r[:, None], z[:, None], nr[:, None], nz[:, None]); inner = np.broadcast_to((s > SO+.004)[:, None], p.shape[:2]).astype(F)
    du = np.maximum(tau*r/len(u), 1e-4)[:, None]; dv = np.maximum(np.abs(np.gradient(s)), 2e-5)[:, None]
    return p, n, inner, du.astype(F), dv.astype(F), None
def grid_faces(nr, nc):
    i = np.arange(nr-1)[:, None]*nc; j = np.arange(nc)[None]; j2 = (j+1) % nc; return np.stack([i+j, i+j2, i+nc+j2, i+nc+j], -1).reshape(-1, 4).astype(np.int32)
def grid_uv(us, vs): g = np.stack(np.broadcast_arrays(us[None], vs[:, None]), -1); return np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]], -2).reshape(-1, 4, 2).astype(F)
def wall_mesh():
    step = G['step']; nth = int(tau*RB/step)
    so = np.linspace(0, SO, int(SO/step)); sm = np.linspace(SO, SM, int(.12/step))[1:]; si = np.linspace(SM, SE, int((SE-SM)/(step*4)))[1:]; s = np.r_[so, sm, si]
    r, z, nr, nz = prof(s); th = np.arange(nth)/nth*tau; V = []
    for a in range(0, len(s), 128):
        k = slice(a, a+128); p, n = shell(th[None], r[k, None], z[k, None], nr[k, None], nz[k, None]); inner = np.broadcast_to((s[k] > SO+.004)[:, None], p.shape[:2]).astype(F)
        V.append(p+n*surface(p, n, inner, False)[..., None])
    V = np.concatenate(V).astype(F); vv = np.interp(s, [0, SO, SM, SE], [0, .80, .90, 1])
    return V.reshape(-1, 3), grid_faces(len(s), nth), grid_uv(np.arange(nth+1)/nth, vv)
# ---------------------------------------------------------------- handles
def bez(P, t): a, b, c, d = P; t = t[:, None]; return (1-t)**3*a+3*(1-t)**2*t*b+3*(1-t)*t*t*c+t**3*d
HANDLES = []
for i, (th, (z1, z2)) in enumerate(zip(HAND, HZ)):
    out_ = np.array([math.cos(th), math.sin(th), 0]); up = np.array([0, 0, 1.]); lift = G['lift']+RG.uniform(-.006, .006); reach = G['reach']+RG.uniform(-.005, .005)
    a = out_*(r_out(z1)-.004)+up*z1; d = out_*(r_out(z2)-.005)+up*z2; far = max(r_out(z1), r_out(z2))
    b = out_*(far+reach)+up*(z1+lift); c = out_*(max(far+reach*.35, r_out(z2)+reach*.9))+up*(z2+(z1-z2)*.55)
    t = np.linspace(0, 1, 400); C = bez((a, b, c, d), t); C = resample(C, 400); HANDLES.append((C, np.array([-math.sin(th), math.cos(th), 0]), float(np.linalg.norm(np.diff(C, axis=0), axis=1).sum()), i))
def handle_points(i, t, ang):
    C, side, L, _ = HANDLES[i]; tt = np.linspace(0, 1, len(C)); c = np.stack([np.interp(t, tt, C[:, k]) for k in range(3)], 1); T = np.stack([np.interp(t, tt, np.gradient(C[:, k])) for k in range(3)], 1); T /= np.linalg.norm(T, axis=1, keepdims=True); N = np.cross(T, side); N /= np.linalg.norm(N, axis=1, keepdims=True)
    dist = np.minimum(t, 1-t)*L; flare = np.clip(1-dist/.048, 0, 1)**2; wide = G['hw']*(1+1.05*flare); thick = G['ht']*(1+.35*flare)
    ca, sa = np.cos(ang), np.sin(ang); ec = np.sign(ca)*np.abs(ca)**.85; es = np.sign(sa)*np.abs(sa)**.85
    groove = 1-.24*np.exp(-(adiff(ang, pi/2)/.33)**2)*(1-flare[:, None])+.10*np.exp(-(adiff(ang, pi/2-.62)/.3)**2)+.10*np.exp(-(adiff(ang, pi/2+.62)/.3)**2)
    nrm = (side[None, None]*(ca/G['hw'])[None, :, None]+N[:, None]*(sa/G['ht'])[None, :, None]); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    p = c[:, None]+side[None, None]*(wide[:, None]*ec[None])[..., None]+N[:, None]*(thick[:, None]*es[None]*groove)[..., None]
    rho = np.hypot(p[..., 0], p[..., 1]); gap = rho-r_out(p[..., 2]); k = (flare**.6)[:, None]*.93
    new = np.where(gap > -.002, gap*(1-k)-.0012*k, gap); sc = (r_out(p[..., 2])+new)/np.maximum(rho, 1e-5); p[..., 0] *= sc; p[..., 1] *= sc
    z = p[..., 2]; ov = 1+G['crook']*.022*np.sin(2*np.arctan2(p[..., 1], p[..., 0])+OV+z*5); p[..., 0] = p[..., 0]*ov+LEAN[0]*(z/H)**2; p[..., 1] = p[..., 1]*ov+LEAN[1]*np.sin(pi*z/H)
    return p.astype(F), nrm.astype(F), dist, L
STAMP = np.random.default_rng(int(G['seed'])+5)
MARKS = [(STAMP.uniform(-.011, .011), STAMP.uniform(-.0055, .0055), STAMP.uniform(-1.2, 1.2), STAMP.uniform(.0025, .006)) for _ in range(9)]
def stamp(i, t, ang, L):
    "a pressed oblong with marks that are no letters, on the top of the first handle"
    a = (t*L-L*.30)[:, None]*np.ones((1, len(ang))); b = (adiff(ang, pi/2)*G['hw'])[None]*np.ones((len(t), 1))
    if i: z = np.zeros(a.shape, F); return z, z+1
    inside = ss(-np.maximum(np.abs(a)-.015, np.abs(b)-.0085)+.0009*np.sin(a*900+b*700), -.001, .001)
    rim = np.exp(-(np.maximum(np.abs(a)-.015, np.abs(b)-.0085)/.0014)**2); m = np.zeros(a.shape)
    for x, y, an, ln in MARKS:
        u = (a-x)*math.cos(an)+(b-y)*math.sin(an); v = -(a-x)*math.sin(an)+(b-y)*math.cos(an); m = np.maximum(m, ss(-np.maximum(np.abs(u)-ln/2, np.abs(v)-.0008), -.0006, .0004))
    hgt = -.0016*inside+.0013*m*inside+.0006*rim
    return hgt.astype(F), (1-.5*inside*(1-m)+.12*m*inside).astype(F)
def handle_mesh(i):
    step = G['step']; L = HANDLES[i][2]; nt = int(L/step)+2; na = int(tau*G['hw']/step)+8; t = np.linspace(0, 1, nt); ang = np.arange(na)/na*tau
    p, n, dist, _ = handle_points(i, t, ang)
    d = surface(p, n, np.zeros(p.shape[:2], F), False); d = d*np.clip(dist/.03, 0, 1)[:, None]+.0011*noise(p, 55, 70)+.0005*noise(p, 150, 76)
    for x, aa, R in ((.012, 1.3, .010), (.016, 2.2, .009), (.028, 1.7, .011)):
        for end in (x, L-x): w = np.hypot((t*L-end)[:, None], adiff(ang, aa)[None]*G['hw'])/R; d -= .0025*np.clip(1-w*w, 0, 1)**1.3
    d += stamp(i, t, ang, L)[0]
    p = p+n*d[..., None]
    uv = grid_uv(np.arange(na+1)/na*.999, t); uv[..., 1] = uv[..., 1]*.5+.5*i
    return p.reshape(-1, 3).astype(F), grid_faces(nt, na), uv
def handle_maps():
    w = TS//2; hh = TS//2; parts = []
    for i in (0, 1):
        def point(v, u, i=i):
            p, n, dist, L = handle_points(i, v, u*tau); du = F(tau*G['hw']*.82/len(u)); dv = np.full((len(v), 1), L/hh, F)
            return p, n, np.zeros(p.shape[:2], F), du, dv, stamp(i, v, u*tau, L)
        maps(f'h{i}', w, hh, point)
    for s in 'cnr':
        a = np.asarray(Image.open(f'{OUT}/tex/h0_{s}.png')); b = np.asarray(Image.open(f'{OUT}/tex/h1_{s}.png')); Image.fromarray(np.concatenate([b, a])).save(f'{OUT}/tex/hand_{s}.png', compress_level=1); os.remove(f'{OUT}/tex/h0_{s}.png'); os.remove(f'{OUT}/tex/h1_{s}.png')
# ---------------------------------------------------------------- the stopper: pitch over a plug, whole, broken or gone
def stopper():
    nr, na = 70, 220; rr = np.linspace(0, 1, nr)**.8; ang = np.arange(na)/na*tau; R = rim_i+.004; x = rr[:, None]*R*np.cos(ang); y = rr[:, None]*R*np.sin(ang)
    p = np.stack([x, y, np.full(x.shape, H-.012)], -1).astype(F); p[..., 2] += (.006*(1-rr[:, None]**2)+.0028*noise(p, 55, 71)+.0009*noise(p, 190, 72)+.004*(rr[:, None]**8)).astype(F)
    p[..., 0] += LEAN[0]; p[..., 1] += 0
    F_ = grid_faces(nr, na)[:, ::-1]
    if G['seal'] == 1: cx = p.reshape(-1, 3)[F_].mean(1); F_ = F_[(cx[:, 0]-LEAN[0])*math.cos(CAM)+cx[:, 1]*math.sin(CAM)+.012*noise(cx, 80, 73) < -.002]
    return p.reshape(-1, 3), F_, np.zeros((len(F_), 4, 2), F)
log('form ready'); P = {}
V, Fc, uv = wall_mesh(); P['wall_v'], P['wall_f'], P['wall_uv'] = V, Fc, uv; log('wall', len(Fc)*2, 'triangles')
hv = [handle_mesh(0), handle_mesh(1)]; P['hand_v'] = np.concatenate([hv[0][0], hv[1][0]]); P['hand_f'] = np.concatenate([hv[0][1], hv[1][1]+len(hv[0][0])]); P['hand_uv'] = np.concatenate([hv[0][2], hv[1][2]])
if G['seal'] < 2: P['stop_v'], P['stop_f'], P['stop_uv'] = stopper()
P['z0'] = np.array([float(V[:, 2].min()), H, CAM, HAND[0]]); np.savez(OUT+'/mesh.npz', **P); log('handles, stopper')
maps('wall', TS, TS, wall_point, strip=max(64, 524288//TS)); log('wall maps'); handle_maps(); log('handle maps')
