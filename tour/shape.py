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
RC = np.random.default_rng(int(G['seed'])+11)                       # the events have their own draw
chips = []                                                          # conchoidal flakes: (place, radius, depth per radius, outline, side the blow came from)
RF = np.random.default_rng(int(G.get('eseed', G['seed']))+23)
def flake(c, R, dep):
    o = np.clip(1+RF.normal(0, .30, 11), .5, 1.6); o[RF.integers(11)] *= 1.35
    chips.append((c, float(R), float(dep), np.r_[o, o[0]].astype(F), float(RF.uniform(0, tau))))
def clear(c, R): return all(np.linalg.norm(c-at(h, zz)) > R+.045 for h, pair in zip(HAND, HZ) for zz in pair)
CH = G.get('chip', 1.0)
for _ in range(int(round((1+G['damage']*3)*CH))):                    # a few big ones, broken in from an edge
    w = RF.random(); th = CAM+RF.normal(0, .8)
    if w < .7: c = at(th, H-.001+RF.uniform(-.004, .003), .006); flake(c, RF.uniform(.008, .016)*(.75+.6*G['damage']), .27)
    else: flake(at(th, RF.uniform(.008, .03), .002), RF.uniform(.008, .015), .24)
for _ in range(int(round((25+G['damage']*45)*CH))):                  # many tiny ones on the edges
    w = RF.random(); th = CAM+RF.normal(0, 1.1); R = .0009+.0028*RF.random()**2.5
    if w < .65: flake(at(th+0, H+RF.choice((-.013, -.001, .004))+RF.normal(0, .0015), .004), R, .38)
    else: flake(at(th, RF.uniform(.004, .05), .001), R, .35)
cracks = [(CAM+RF.normal(0, .7), RF.uniform(.25, .72)*H, RF.uniform(.014, .045), RF.uniform(-.7, .7)) for _ in range(int(G.get('crk', 1 if G['age'] > .6 else 0)))]
twigs = [[(RF.uniform(.2, .8), RF.choice((-1, 1)), RF.uniform(.003, .009), RF.uniform(-1.1, 1.1)) for _ in range(int(RF.integers(0, 3)))] for _ in cracks]
# pitch runs: few, short, thick at the mouth end of the run, a bead at the tip: angle, top, length, half width, drift, phase, smeared
nd = int(G.get('ndrip', min(3, int(G['oil']*4))))
drips = [(CAM+RF.uniform(-1.1, 1.1), H-.004, float(RF.uniform(.03, .10)), float(RF.uniform(.0020, .0034)), float(RF.uniform(-.25, .25)), float(RF.uniform(0, 6)), bool(RF.random() < G.get('smear', .3))) for _ in range(nd)]
dimples = []
for th, (z1, z2) in zip(HAND, HZ):
    for z, sg in ((z1, 1), (z2, -1)):
        for m in range(3): dimples.append((at(th+(m-1)*.022/max(r_out(z), .05)*1.4+RG.normal(0, .02), z-sg*.031+RG.normal(0, .003)), RG.uniform(.008, .011), RG.uniform(.0018, .0028)))
joints = [(at(th, z), th, z, sg, float(RF.uniform(0, 6)), float(RF.choice((-1, 1)))) for th, pair in zip(HAND, HZ) for z, sg in zip(pair, (1, -1))]
barn = []                                                           # old shells: small cones in groups
for _ in range(int(round(G['salt']*9))):
    th = G['saltdir']+RC.normal(0, .55); z = abs(RC.normal(.07, .14)) % (H*.6)+.035; big = RC.uniform(.0036, .0056)
    for _ in range(int(RC.integers(5, 17))):
        barn.append((at(th+RC.normal(0, .10), float(np.clip(z+RC.normal(0, .011), .02, H*.8))), float(big*RC.uniform(.45, 1.0))))
water = [H*f+RC.uniform(-.015, .015) for f in (.20, .36, .25+.38*G['salt'])]         # where the water stood
bands = [(min(HZ[0][1], HZ[1][1])-.026, RC.uniform(-.035, .035)), (zn+(H-.062-zn)*.42, RC.uniform(-.03, .03))]      # rope: under the handles, on the neck
brush = [(RC.uniform(0, tau), tau*RC.uniform(.90, 1.10), RC.uniform(-.004, .004)) for _ in range(2)]
def near(p, c, R):
    m = (np.abs(p[..., 0]-c[0]) < R) & (np.abs(p[..., 1]-c[1]) < R) & (np.abs(p[..., 2]-c[2]) < R)
    return np.nonzero(m) if m.any() else None
def surface(p, n, inner, maps):
    "d = depth for the mesh; with maps also h (fine height), colour, roughness"
    z = p[..., 2]; th = np.arctan2(p[..., 1], p[..., 0]); out = (1-inner).astype(F)
    n1 = noise(p, 9, 1); n2 = noise(p, 33, 2)
    # throwing rings: an irregular spiral of finger furrows
    y = z/G['pitch']+th/tau+1.5*noise(p*np.array([.15, .15, 1], F), 34, 3)+.5*noise(p, 11, 4)+.12*noise(p, 38, 104)
    amp = .15+1.5*TAB[(np.floor(y+.5).astype(np.int32)*977+int(G['seed'])) & 65535]**1.6      # every turn its own depth
    wipe = 1-G.get('wipe', .85)*ss(noise(p, 13, 107)+.45*noise(p, 31, 108), -.05, .45)        # wet hands took them away here and there
    ring = ((((y % 1)*2-1)**2+.012)**.375-.19)*amp*wipe*1.15-.4*wipe
    d = ring*G['rings']*.40*G.get('ringamp', 1.0)*np.clip(.7+1.2*noise(p, 9, 5)+.6*noise(p, 27, 74), .0, 1.5)*(1+.9*inner)*ss(z, .03, .07)
    y2 = z/(G['pitch']*.31)+th/tau*2+.5*noise(p, 30, 6); d += .00016*np.sin(y2*tau+2.5*noise(p, 45, 109))*np.clip(noise(p, 19, 7)*1.6, 0, 1)*wipe
    d += .0019*n1+.00065*n2+.00022*noise(p, 90, 8)
    dirtj = np.zeros(z.shape, F)
    for c, R, dep in dimples[1::3]:                                   # one shallow oval thumb mark by each joint
        i = near(p, c, R*1.8)
        if i:
            q = p[i]-c; w = np.sqrt(q[:, 0]**2+q[:, 1]**2+(q[:, 2]*.65)**2)/(R*1.15)*(1+.15*noise(p[i], 120, 111))
            d[i] += (-dep*.55*np.clip(1-w*w, 0, 1)+.0004*np.exp(-((w-1.05)/.18)**2))*out[i]
    for m, (c, th0, z0, sg, ph, turn) in enumerate(joints):           # clay pressed on and wiped down and aside onto the wall
        i = near(p, c, .065)
        if i:
            q = p[i]; x = adiff(th[i], th0)*np.hypot(q[:, 0], q[:, 1]); y_ = z[i]-z0; low_ = noise(q, 60, 112+m)
            off_ = (np.hypot(q[:, 0], q[:, 1])-r_out(q[:, 2]))/.020                       # away from the wall it ends
            e = np.sqrt((x/.030)**2+(y_/np.where(y_*sg < 0, .036, .022))**2+off_**2)*(1+.28*low_+.10*noise(q, 170, 116))
            hill = np.clip(1-(e/1.15)**2, 0, 1)**1.5
            ang = np.arctan2(y_, x); ring_ = np.stack([np.cos(ang)*.028+ph, np.sin(ang)*.028, e*.004], -1); fan = noise(ring_, 230, 120+m)+.5*noise(ring_*np.array([1, 1, 2.4]), 520, 124+m)
            drag = fan*ss(e, .35, .7)*(1-ss(e, 1.05, 1.55))*np.clip(.6-turn*np.cos(ang)*.5+.5*(-sg*np.sin(ang)), .1, 1.2)
            d[i] += (.0066*hill+.00075*drag-.0004*np.exp(-((e-1.12)/.09)**2)*np.clip(low_*2, 0, 1))*out[i]
            dirtj[i] = np.maximum(dirtj[i], np.clip(-drag*1.6, 0, 1)*.6+np.exp(-((e-1.12)/.13)**2)*np.clip(low_*2+.2, 0, 1)*.5)
    raw = np.zeros(z.shape, F); dirt = np.zeros(z.shape, F)
    for m, (c, R, dep, outline, blow) in enumerate(chips):
        i = near(p, c, R*2.2)
        if i:
            q = p[i]-c; pi_ = p[i]; rc = math.hypot(c[0], c[1])+1e-9
            u = (-q[:, 0]*c[1]+q[:, 1]*c[0])/rc; v = q[:, 2]; back = (q[:, 0]*c[0]+q[:, 1]*c[1])/rc
            an = (np.arctan2(v, u)-blow) % tau/tau*11; rim = np.interp(an, np.arange(12), outline)
            w = np.sqrt(u*u+(v*1.25)**2+(back*.7)**2)/(R*rim)*(1+.22*noise(pi_, 230, 20+m % 40)+.10*noise(pi_, 600, 40+m % 40))
            k = np.clip((1-w)*R/.00035, 0, 1); side = (u*math.cos(blow)+v*math.sin(blow))/(R*1.2)
            scoop = np.clip((1-w)*2.6, 0, 1)*np.clip(.62+.75*side, .15, 1.35)          # steep where the blow came, feathering away
            ripple = np.sin(np.hypot(u-R*math.cos(blow), v-R*math.sin(blow))/R*13+2*noise(pi_, 160, 60))*.09
            facet = .34*noise(pi_, 1.0/R, 61)+.14*noise(pi_, 2.8/R, 62)
            d[i] -= k*R*dep*np.clip(.25+scoop*(1+ripple+facet), 0, 2)
            raw[i] = np.maximum(raw[i], k)
            dirt[i] = np.maximum(dirt[i], k*ss(w, .62, .95)*np.clip(.35+side*.8+.9*noise(pi_, 300, 63), 0, 1))
    crack = np.zeros(z.shape, F); rad = np.hypot(p[..., 0], p[..., 1])
    for m, (ct, cz, L, slant) in enumerate(cracks):
        s = (z-cz)/L+.5; bend = .004*noise(p, 45, 80+m)+.0016*noise(p, 160, 90+m); x = adiff(th, ct+slant*(z-cz)*3)*rad+bend
        k = np.clip(1-np.abs(x)/(.00032*np.clip(np.sin(pi*np.clip(s, 0, 1)), 0, 1)**.6+1e-7), 0, 1)*((s > 0) & (s < 1))*out; crack = np.maximum(crack, k)
        for at_, side_, ln, sl in twigs[m]:
            zb = cz+(at_-.5)*L; u = adiff(th, ct+slant*(zb-cz)*3)*rad*side_+(.004*noise(np.array([ct, 0, zb], F), 45, 80+m))*side_; t = u/ln
            dz = z-zb-sl*u+.0014*noise(p, 210, 95+m)
            k = np.clip(1-np.abs(dz)/(.00022*np.clip(1-t, 0, 1)+1e-7), 0, 1)*((t > 0) & (t < 1))*out; crack = np.maximum(crack, k*.8)
    d -= .00035*crack
    # salt: a thin grainy crust where the water stood, and in the furrows below it
    side = ss(np.cos(adiff(th, G['saltdir']))+.45*noise(p, 13, 9)+.25*noise(p, 41, 10), -.05, .95)
    wz = z+.010*noise(p, 22, 11)+.004*noise(p, 90, 96)
    line = sum(np.exp(-(np.where(wz > h0, (wz-h0)/.007, (h0-wz)/.030))**2)*f for h0, f in zip(water, (1.0, .75, .9)))
    under = ss(-(wz-water[2]), -.005, .015)*(np.clip(-ring*2.2, 0, 1)*.8+.12)
    salt = np.clip((line+under)*(.25+.75*side)*G['salt']*1.55*np.clip(.75+.9*noise(p, 34, 97), 0, 1)*ss(noise(p, 15, 196)+.5*noise(p, 47, 197), -.35, .35), 0, 1)*out*(1-raw)
    grain = noise(p, 300, 12); lumps = np.clip(noise(p, 150, 14)+salt-.75, 0, 1)
    d += salt*(lumps*.0008+.00025*np.clip(noise(p, 310, 15), 0, 1))
    shell_ = np.zeros(z.shape, F); apex = np.zeros(z.shape, F)
    for m, (c, R) in enumerate(barn):
        i = near(p, c, R*1.3)
        if i:
            q = p[i]-c; w = np.sqrt((q*q).sum(1))/R*(1+.18*noise(p[i], 280, 100)); cone = np.clip((1-w)/.85, 0, 1)
            ridge = 1+.16*np.sin(np.arctan2(q[:, 2], q[:, 0]+q[:, 1])*11+m)
            d[i] = d[i]+np.maximum(cone*R*.62*ridge-.0*w, 0)*out[i]; shell_[i] = np.maximum(shell_[i], np.clip((1.0-w)*6, 0, 1)*out[i]); apex[i] = np.maximum(apex[i], cone*out[i])
    # rope: rubbed smooth and bright, with the lay of the fibres
    rope = np.zeros(z.shape, F); fib = noise(np.stack([p[..., 0], p[..., 1], z*5+p[..., 0]*2], -1), 190, 16)
    for m, (hz, tilt) in enumerate(bands):
        dz = z-hz-tilt*np.cos(th-CAM)-.002*noise(p, 25, 17+m)
        w = np.exp(-(dz/.011)**4)+.6*np.exp(-((dz-.022-.004*noise(p, 9, 19+m))/.0045)**2)
        rope = np.maximum(rope, np.clip(w*ss(noise(p, 16, 23+m)+.4*noise(p, 55, 27), -.05, .6), 0, 1)*(.75+.25*G['scuff'])*out)
    d -= .0005*rope
    oil = np.zeros(z.shape, F); drop = np.zeros(z.shape, F); relief = np.zeros(z.shape, F); film_ = np.zeros(z.shape, F)
    for m, (ct, top, L, w, drift, ph, smeared) in enumerate(drips):
        c = at(ct, top-L*.5); i = near(p, c, L*.5+.06)
        if not i: continue
        q = p[i]; zz = z[i]; t = (top-zz)/L; tc = np.clip(t, 0, 1); rr = np.hypot(q[:, 0], q[:, 1])
        x = adiff(th[i], ct+drift*tc*tc+.07*np.sin(tc*5+ph)*tc+.06*noise(q, 55, 130+m))*rr
        wz = w*np.clip(1.85-1.05*ss(tc, 0, .5)+.55*noise(q, 75, 150+m)+.25*noise(q, 210, 160+m)+.45*ss(t, .8, .97), .5, 2.3)
        run = (t > -.05) & (t < .975)
        prof_ = np.sqrt(np.clip(1-(x/wz)**2, 0, 1))*run*(1-ss(t, .93, .975))   # a rounded ridge
        by = (t-.965)*L; bead = np.sqrt(np.clip(1-(x/(w*1.25))**2-(by/np.where(by > 0, w*1.0, w*3.0))**2, 0, 1))
        k = np.maximum(ss(wz-np.abs(x), -.00025, .00035)*run, ss(bead, .05, .35))
        oil[i] = np.maximum(oil[i], k*out[i]); drop[i] = np.maximum(drop[i], bead*out[i])
        relief[i] = np.maximum(relief[i], np.maximum(prof_*(.55+.3*(1-tc)), bead*1.5)*out[i])
        if smeared:                                                    # a thumb drew it aside while it was soft
            cz = top-L*.55; xx = adiff(th[i], ct)*rr; s_ = xx/.028; yy = (zz-cz+xx*.35)/(.010*np.clip(1-.5*s_, .4, 1.4))
            sm = np.clip(1-yy*yy, 0, 1)*ss(s_, -.15, .08)*(1-ss(s_, .45, 1.1))
            streak = np.clip(.55+1.3*noise(np.stack([xx*.12, yy*.007, zz*.03], -1), 520, 170+m), 0, 1)
            film_[i] = np.maximum(film_[i], sm*streak*out[i]); oil[i] *= 1-sm*.35*(s_ > -.1)
    d += .0011*relief
    if not maps: return d
    base = np.array(G['color'], F); scan = triplanar(CC, p, n, F(.30)); fine = triplanar(CD, p, n, F(.16))
    col = (base*.72+base.mean()*.28+np.array([.012, .012, .01], F))*(1+(scan-1)*1.5)[..., None]
    fire = ss(noise(p, 6.5, 24)+.35*noise(p, 19, 25), .18, .75)[..., None]; col = col*(1-fire*.36)+fire*np.array([.012, .012, .014], F)*1
    warm = ss(noise(p, 8, 26), .1, .8)[..., None]; col = col*(1+warm*np.array([.17, .03, -.08], F))
    col *= (1+.13*noise(p, 60, 27)+.07*noise(p, 200, 28)+.035*ring+.12*noise(p, 17, 75))[..., None]
    def mix(c, k): col[...] += (np.asarray(c, F)-col)*np.clip(k, 0, 1)[..., None]
    rough = .74+.07*noise(p, 40, 29)
    h = fine*.00007+.00006*noise(p, 420, 30)+.00011*noise(p, 150, 31)
    clump = ss(noise(p, 24, 98)+.5*noise(p, 70, 99), .10, .70); size = noise(p, 45, 101)
    grit = np.clip((noise(p, 430, 32)-.66)*6, 0, 1)*(.3+.7*clump); mix((.55, .47, .36), grit*.5); h += grit*.0002
    dark = np.maximum(np.clip((noise(p, 560, 33)-.66)*6, 0, 1), np.clip((noise(p, 300, 102)-.76+.08*size)*8, 0, 1))*clump; mix((.10, .065, .045), dark*.7); h -= dark*.00015
    pit = np.clip((noise(p, 240, 34)-.70+.06*size)*6, 0, 1)*clump*(.4+G['age']); mix(col*.62, pit*.6); h -= pit*.0004
    # slip: a pale wash over the upper part, dipped by hand
    if G['slip'] > 0:
        sl = ss(z+.035*noise(p, 12, 35)+.018*noise(p, 40, 36), bz-.01, bz+.012)*out; mix((.66, .55, .38), sl*G['slip']*np.clip(.85+.5*noise(p, 30, 37)-G['age']*.35*(noise(p, 55, 38)+.6), 0, 1))
    if G['paint'] > 0:
        for m, hz in enumerate((zn-.012, bz+.045)):
            th0, sweep, climb = brush[m]; a = (th-th0) % tau; hair = noise(np.stack([p[..., 0], p[..., 1], z*9], -1), 85, 103+m)
            def stroke(a): return ss(a-.22*hair, 0, .30)*(1-ss(a+.45*hair, sweep-.75, sweep))*((a >= 0) & (a <= sweep))
            cover = np.maximum(stroke(a), stroke(a+tau))
            half = (.0062 if m else .0042)*np.clip(1+.55*noise(p, 19, 105+m)-.5*ss(a, sweep-1.4, sweep), .25, 1.6)
            dz = np.abs(z-hz-climb*(a/tau-.5)*2-.0035*noise(p, 13, 39+m)-.0012*noise(p, 60, 106))
            k = ss(half-dz, -.0008, .0010)*cover*out*np.clip(.80+.55*hair+.4*noise(p, 45, 41), 0, 1)
            mix((.17, .048, .030), k*G['paint']*np.clip(1-G['age']*.55*np.clip(noise(p, 80, 42)+.4, 0, 1), 0, 1))
    # hands and age: grey film, ground dirt
    blot = ss(noise(p, 27, 65)+.5*noise(p, 95, 66), .25, 1.0); mix(col*np.array([.74, .70, .68], F), blot*(.35+.4*G['age']))
    bloom = ss(noise(p, 11, 67)+.6*noise(p, 48, 68)+.3*noise(p, 170, 69), .35, 1.1); mix(col*.6+np.array([.20, .17, .13], F), bloom*(.2+.5*G['age']))
    film = ss(noise(p, 17, 43)+.4*noise(p, 70, 44), -.2, .9)*G['age']; mix(col*.72+np.array([.05, .045, .035], F), film*.75)
    low = ss(-z+.035*noise(p, 30, 45), -.14, -.01)*out; mix((.12, .09, .062), low*(.35+.45*G['age']))
    gr = np.clip(-ring*2, 0, 1); mix((.17, .12, .08), gr*G['age']*.27*np.clip(.6+noise(p, 25, 46), 0, 1))
    halo = ss(noise(p, 14, 47)+.3*noise(p, 50, 48), .15, .8)*ss(z, H*.84, H*.95)*ss(G['oil'], .2, 1)*out
    mix(col*np.array([.62, .52, .40], F), halo*.45)
    mix((.060, .026, .008), np.clip(film_*1.5, 0, .9)); mix((.17, .075, .022), oil*.76); mix((.052, .027, .011), ss(relief, .42, .85)*oil*np.clip(.8+.4*noise(p, 90, 140)+drop, 0, .95)); rough = rough-oil*(.40+.10*noise(p, 60, 145))-film_*.30-halo*.12; h += relief*.0008+film_*.00012*noise(p, 400, 141)
    mix(col*1.10+np.array([.07, .06, .045], F), rope*np.clip(.30+.6*fib, 0, .6)); rough = rough-rope*.16; h += rope*fib*.00030
    # pitch round the mouth
    pitch = ss(z+.006*noise(p, 60, 49)+.012*np.clip(noise(p, 22, 50), 0, 1), H-.019, H-.015) if G['seal'] < 2 else ss(z+.02*noise(p, 45, 49)-.012, H-.012, H-.008)*.8
    pitch = pitch*ss(-np.hypot(p[..., 0]-LEAN[0], p[..., 1]), -RL-.007, -RL-.002)*np.clip(.9+.5*noise(p, 45, 77), 0, 1)
    pitch = np.maximum(pitch, inner*ss(noise(p, 25, 51), -.1, .3)*.9); mix((.018, .014, .011), pitch*.96); rough = rough-pitch*.42; h += pitch*.0002*noise(p, 90, 52)
    mix(col*.45, crack*.85); h -= crack*.0005; mix(col*.62, dirtj*.45)
    core_ = np.zeros_like(col); core_[...] = base*.55+np.array([.24, .175, .12], F); core_ *= (1+.16*noise(p, 180, 53)+.10*noise(p, 520, 54)+.10*noise(p, 45, 55))[..., None]
    col += (core_-col)*(raw*.96)[..., None]
    sand = np.clip((noise(p, 900, 142)-.45)*3, 0, 1)*raw; mix((.62, .54, .42), sand*.45); speck = np.clip((noise(p, 700, 143)-.5)*4, 0, 1)*raw; mix((.14, .09, .06), speck*.8)
    mix((.20, .125, .072), dirt*.70)
    rough = np.maximum(rough, raw*.94); h += raw*(.00045*noise(p, 330, 56)+.00022*noise(p, 800, 57)+.0003*noise(p, 150, 144))+sand*.00025-speck*.0002
    wet = salt*np.clip(.55+.8*noise(p, 380, 58)+.5*noise(p, 130, 59)+lumps*.6, 0, 1); mix((.70, .66, .57), wet*.94)
    mix((.20, .21, .11), salt*ss(noise(p, 21, 61)+.4*noise(p, 120, 62), .45, .9)*ss(-z, -H*.30, -H*.10)*.6)
    mix(np.array([.68, .62, .50], F)*(1+.16*noise(p, 400, 63))[..., None]*(.82+.28*apex)[..., None], shell_*.94)
    rough = np.where(salt+shell_ > .25, np.maximum(rough, .80), rough); h += salt*(grain*.00022+.0002*noise(p, 620, 64))
    col *= F(1.07)
    return d, h, np.clip(col, 0, 1), np.clip(rough, .11, 1)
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
    dist = np.minimum(t, 1-t)*L; flare = np.clip(1-dist/.055, 0, 1)**2; lobe = noise(np.stack([np.cos(ang), np.sin(ang), np.full(len(ang), i*3.0)], -1), 2.3, 180)[None]; end_ = (t > .5)[:, None]*7.0
    wide = G['hw']*(1+.42*flare); thick = G['ht']*(1+.22*flare)*(1-.45*ss(flare, .55, 1)); spread = 1+.10*(flare[:, None]**1.5)*(lobe+.3*np.sin(ang[None]*2+end_))
    ca, sa = np.cos(ang), np.sin(ang); ec = np.sign(ca)*np.abs(ca)**.85; es = np.sign(sa)*np.abs(sa)**.85
    groove = 1-.24*np.exp(-(adiff(ang, pi/2)/.33)**2)*(1-flare[:, None])+.10*np.exp(-(adiff(ang, pi/2-.62)/.3)**2)+.10*np.exp(-(adiff(ang, pi/2+.62)/.3)**2)
    nrm = (side[None, None]*(ca/G['hw'])[None, :, None]+N[:, None]*(sa/G['ht'])[None, :, None]); nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    p = c[:, None]+side[None, None]*(wide[:, None]*ec[None]*spread)[..., None]+N[:, None]*(thick[:, None]*es[None]*groove)[..., None]
    rho = np.hypot(p[..., 0], p[..., 1]); gap = rho-r_out(p[..., 2]); k = (flare**.5)[:, None]*.96
    new = np.where(gap > -.002, gap*(1-k)+.0002*k-.0055*ss(flare, .50, .95)[:, None], gap); sc = (r_out(p[..., 2])+new)/np.maximum(rho, 1e-5); p[..., 0] *= sc; p[..., 1] *= sc
    z = p[..., 2]; ov = 1+G['crook']*.022*np.sin(2*np.arctan2(p[..., 1], p[..., 0])+OV+z*5); p[..., 0] = p[..., 0]*ov+LEAN[0]*(z/H)**2; p[..., 1] = p[..., 1]*ov+LEAN[1]*np.sin(pi*z/H)
    return p.astype(F), nrm.astype(F), dist, L
def handle_chips():
    for i in (0, 1):
        for n_ in range(int(round((3+G['damage']*8)*CH))):
            t = float(RF.uniform(.44, .86) if i == 0 else RF.uniform(.15, .85)); ang = float(pi/2+RF.choice((-1, 1))*RF.uniform(.35, 1.3))
            c = handle_points(i, np.array([t]), np.array([ang]))[0][0, 0]; flake(c, .007*(.7+.5*G['damage']) if n_ == 0 and RF.random() < G['damage'] else .0009+.002*RF.random()**2, .30)
handle_chips()
STAMP = np.random.default_rng(int(G['seed'])+5)
DOL = [(-.0098, -.0016, .0003), (-.0068, -.0002, .0011), (-.0040, .0016, .0019), (-.0004, .0026, .0023), (.0032, .0018, .0018), (.0058, -.0002, .0011), (.0074, -.0024, .0006)]
FINS = [[(-.0006, .0044, .0004), (.0012, .0066, .0002)], [(.0070, -.0022, .0006), (.0102, -.0018, .0002)], [(.0074, -.0024, .0006), (.0072, -.0054, .0002)], [(-.0030, -.0002, .0006), (-.0012, -.0030, .0002)], [(-.0090, -.0016, .0004), (-.0118, -.0030, .0002)]]
def stamp(i, t, ang, L):
    "a shallow pressed oblong with soft raised edges and a worn raised dolphin, on the first handle: height, colour factor"
    a = (t*L-L*.30)[:, None]*np.ones((1, len(ang))); b = (adiff(ang, pi/2)*G['hw'])[None]*np.ones((len(t), 1))
    if i: z = np.zeros(a.shape, F); return z, z+1
    q = np.stack([a, b, np.zeros_like(a)], -1).astype(F); sd = np.maximum(np.abs(a)-.0150, np.abs(b)-.0098)+.0011*noise(q, 150, 190)
    inside = ss(-sd, -.0012, .0012); lip = np.exp(-((sd-.0012)/.0015)**2)
    sign = np.zeros(a.shape)
    for chain in [DOL]+FINS:
        for (x0, y0, r0), (x1, y1, r1) in zip(chain[:-1], chain[1:]):
            dx, dy = x1-x0, y1-y0; s_ = np.clip(((a-x0)*dx+(b-y0)*dy)/(dx*dx+dy*dy), 0, 1); r = r0+(r1-r0)*s_
            e = np.hypot(a-x0-dx*s_, b-y0-dy*s_)/(r*1.35+.0002); sign = np.maximum(sign, ss(1-e, -.15, .55))
    eye = np.exp(-(np.hypot(a+.0048, b-.0004)/.0005)**2); worn = np.clip(1-.65*ss(noise(q, 95, 191), .15, .7), .3, 1)
    hgt = -.0009*inside+(.00130*sign-.0004*eye)*worn*inside+.00055*lip*np.clip(.7+noise(q, 130, 192), .1, 1.2)+.00008*noise(q, 500, 193)*inside
    return hgt.astype(F), (1-.24*inside*(1-sign*worn)+.10*sign*worn).astype(F)
def handle_mesh(i):
    step = G['step']; L = HANDLES[i][2]; nt = int(L/step)+2; na = int(tau*G['hw']/step)+8; t = np.linspace(0, 1, nt); ang = np.arange(na)/na*tau
    p, n, dist, _ = handle_points(i, t, ang)
    d = surface(p, n, np.zeros(p.shape[:2], F), False); d = d*np.clip(dist/.03, 0, 1)[:, None]+.0011*noise(p, 55, 70)+.0005*noise(p, 150, 76)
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
