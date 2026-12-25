"""A three-legged stool: a hewn round seat worn hollow, legs set through it and wedged, three rungs."""
import math, numpy as np
from fine import AGE, Part, Life, at, noise, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
WOOD, FOOT = 'wood_planks', .045
CUT = -.043          # the slab opened along its grain (x), this far from the middle
def life(r, H, T, feet):
    """the numbers are those of stool.md"""
    L = Life(6); R = L.R; U = (0, 0, 1); q = lambda w: np.hypot(w[:, 0], w[:, 1])/r; top = lambda w, n: np.clip((w[:, 2]-H+.030)/.006, 0, 1)*np.clip(n[:, 2]*2, 0, 1); ang = lambda w, a: np.abs((np.arctan2(w[:, 1], w[:, 0])-a+math.pi) % (2*math.pi)-math.pi)
    L.add(BLEACH, lambda w, n: np.clip(1.22-q(w+[.012, .01, 0])**3*1.7+.45*noise(w*[.18, 1, 1], 45, 3)+.35*noise(w, 11, 3), 0, 1)*top(w, n), 0, .35)                                          # 1
    L.add(POLISH, lambda w, n: .55*np.exp(-(q(w)/.55)**4)*top(w, n), 0, .5)
    L.add(GRIME, lambda w, n: .75*np.exp(-((q(w)-.84-.05*noise(w, 9, 4))/.075)**2)*np.clip(.55+1.2*noise(w, 16, 5), 0, 1)*top(w, n), 0, .6); L.add(WEAR, lambda w, n: .75*np.exp(-((q(w)-.985)/.035)**2)*np.clip(.4+1.4*noise(w, 14, 6), 0, 1)*(w[:, 2] > H-.03), .0006)
    for a in (.55, .55+math.pi): L.add(POLISH, lambda w, n, a=a: .95*np.exp(-(ang(w, a)/.33)**2)*np.clip((q(w)-.86)/.08, 0, 1)*(w[:, 2] > H-T-.002), .0008)                 # 2
    L.split((1.02*r, CUT, H-.008), (-.035, CUT+.004, H-.008), .0024, .012)                                         # 3
    a = 4.25; m = np.array([.56*r*math.cos(a), .56*r*math.sin(a), H-.012]); L.drag(m, (math.cos(a+1.2), math.sin(a+1.2), 0), (.045*math.cos(a-.4), .045*math.sin(a-.4), 0), U, 17, .062, (.0006, .0009), (.0004, .0009), .22)      # 4
    L.drag((0, 0, H-.015), (1, .3, 0), (-.03, .11, 0), U, 22, .10, (.0006, .0010), (.0001, .0004), .9); L.ring((.045, .035, H-.012), .052, U, .85)
    for x, y, k, m in ((-.06, -.05, .017, .7), (-.02, -.085, .008, .85), (-.095, .03, .012, .6), (.02, .09, .020, .5), (.06, -.095, .009, .8), (.005, -.02, .006, .7), (-.045, .075, .006, .8)): L.spill([(x, y, H-.012), (x+k, y+.2*k, H-.012)], k, m)          # juice and fat, soaked in
    L.add(DARK, lambda w, n: .8*np.clip(noise(w, 260, 11)*3-1.75, 0, 1)*top(w, n), .0004)
    # 7
    for _ in range(26): a = R.uniform(-3.1, 3.1); L.knock((r*1.0*math.cos(a), r*1.0*math.sin(a), H-R.uniform(.004, .034)), R.uniform(.006, .017), R.uniform(.0015, .0055))       # the rim: blows of thirty years
    L.add(WEAR, lambda w, n: .9*np.exp(-(ang(w, -1.05)/.6)**2)*np.clip((q(w)-.80)/.12, 0, 1)*(w[:, 2] > H-.036)*np.clip(.55+1.1*noise(w*[.3, 1, 1], 60, 21), 0, 1), .0006).add(POLISH, lambda w, n: .8*np.exp(-(ang(w, -1.05)/.45)**2)*np.clip((q(w)-.7)/.2, 0, 1)*(w[:, 2] > H-.03))          # the thighs
    for a, l in ((2.7, .035), (.9, .05), (-2.2, .045)): x, y = r*1.01*math.cos(a), r*1.01*math.sin(a); L.split((x, y, H-.006), (x-math.copysign(l, x), y+.002, H-.008), .0011, .005)
    L.ground(.050, .9); L.add(WEAR, lambda w, n: np.clip(1-w[:, 2]/.012, 0, 1)*np.clip(.3+1.5*noise(w, 60, 7), 0, 1), .0025)
    L.add(GRIME, lambda w, n: .85*np.clip((H-T*.45-w[:, 2])/.02, 0, 1)*(w[:, 2] > H-T-.004)*np.clip(.65+noise(w, 14, 8), 0, 1), 0, .4)
    for f, t in feet: L.rub([f+(t-f)*.60, f+(t-f)*.80], .03, .5)
    return L
def parts():
    R = np.random.default_rng(23); u = lambda a, b: float(R.uniform(a, b)); H, r, T = .44, .168, .046; P = []; feet = []; z0 = H-T/2
    def seat(p): q = np.hypot(p[:, 1], p[:, 2])/r; a = np.arctan2(p[:, 2], p[:, 1]); d = (.015*np.clip(1-q*q, 0, 1)+AGE['deep']*np.clip(q-.55, 0, 1)**1.5*(.050*np.exp(-((a+1.05)/.62)**2)+.024*np.exp(-((a-2.0)/.5)**2)+.012*np.cos(3*a+1)**2))*np.clip(p[:, 0]/T*2, 0, 1); s = .10*np.clip(q-.62, 0, 1)*r*np.clip(-p[:, 0]/T*2, 0, 1); return np.stack([p[:, 1], p[:, 2], z0+p[:, 0]-d+s], 1)
    # first the places of the legs, the life needs them
    for i in range(3): a = 2*math.pi*i/3+.35; o = np.array([.62*r*math.cos(a), .62*r*math.sin(a), 0]); feet.append((np.array([1.12*r*math.cos(a), 1.12*r*math.sin(a), 0.]), o+(0, 0, H-.0040)))
    l = life(r, H, T, feet)
    P.append(Part('cyl', (T, r), seat, 300, wood=WOOD, mat='plank', strip=5, tone=(.86, .30), life=l, edge=.013, around=96, rings=5, segs=2, shape=lambda th, t: 1+.030*np.cos(2*th+.7)+.014*np.cos(5*th)+.007*np.cos(11*th+2)-(1-t)*(.030+.022*np.abs(np.sin(6.5*th+.6*np.sin(3*th)))), dents=44, cracks=3, rough=1.0))
    flush = lambda q, up: np.stack([q[:, 0], q[:, 1], np.minimum(q[:, 2], H-.015*np.clip(1-(q[:, 0]**2+q[:, 1]**2)/r**2, 0, 1)+up)], 1)          # the ends of the legs are worn with the seat, a little less than it
    follow = lambda q, z: np.stack([q[:, 0], q[:, 1], H-.015*np.clip(1-(q[:, 0]**2+q[:, 1]**2)/r**2, 0, 1)+z], 1)
    octa = lambda ta: (lambda th, t: (.94+.075*(math.cos(math.pi/8)/np.cos((th % (math.pi/4))-math.pi/8)-.96)/.04*.5)*(1-ta*np.abs(t-.42)**1.4))
    for i in range(3):
        a = 2*math.pi*i/3+.35; o = np.array([.62*r*math.cos(a), .62*r*math.sin(a), 0]); foot = np.array([1.12*r*math.cos(a), 1.12*r*math.sin(a), 0.]); top = o+(0, 0, H-.0040); d = top-foot; L = float(np.linalg.norm(d)); d /= L; x = np.cross((0, 0, 1.), d); x /= np.linalg.norm(x); y = np.cross(d, x)
        def warp(p, f=at(d, x, y, (foot+top)/2, (.007, -.009, .001)[i], 0, L)): q = f(p); q[:, 2] = np.maximum(q[:, 2], 0); return flush(q, .0013)
        P.append(Part('cyl', (L, .0205), warp, 310+i, wood=WOOD, tone=(1.30, .30) if i == 2 else (u(.60, .78), u(.25, .4)), life=l, tool='knife', shape=lambda th, t, k=i: octa(.42)(th+.5*np.sin(3*t+k), t)*(1+.045*np.cos(2*th+k*2+3*t)+.03*np.sin(9*t+k)), edge=.004, around=20, segs=7, dents=14, rough=.45))
        P.append(Part('box', (.034, .0034, .014), lambda p, f=at((math.cos(a+1.2), math.sin(a+1.2), 0), (-math.sin(a+1.2), math.cos(a+1.2), 0), (0, 0, 1), top+(0, 0, -.0060)): follow(f(p), p[:, 2]-.007+.0024), 320+i, wood=WOOD, tone=(.50, .2), life=l, edge=.0008, cracks=0, dents=1, segs=1, rough=.05))
    for i, (h1, h2) in enumerate(((.200, .205), (.250, .245), (.155, .150))):
        (a0, a1), (b0, b1) = feet[i], feet[(i+1) % 3]; p = a0+(a1-a0)*h1/H; q = b0+(b1-b0)*h2/H; d = q-p; L = float(np.linalg.norm(d)); d /= L; x = np.cross((0, 0, 1.), d); x /= np.linalg.norm(x); y = np.cross(d, x)
        if i == 2: l.rub([p+d*L*.25+(0, 0, .011), p+d*L*.75+(0, 0, .011)], .013, 1.0, .0006)          # 5
        def form(p, L=L, i=i): q = p.copy(); q[:, 2] = np.minimum(q[:, 2], .0125-(.0065 if i == 2 else .0015)*np.exp(-(p[:, 0]/L/.27)**4)); return q
        P.append(Part('cyl', (L, .0118), at(d, x, y, (p+q)/2, .002, 0, L), 330+i, wood=WOOD, tone=(u(.66, .9), u(.2, .4)), life=l, tool='knife', form=form, shape=octa(.9), edge=.002, around=12, segs=5, dents=6, rough=.7))
    # the key across the split; it follows the hollow of the seat
    m = (.088, CUT)
    def key(p): q = np.stack([p[:, 0], p[:, 1]*(.45+.75*np.abs(p[:, 0])/.024), p[:, 2]], 1); x = m[0]-q[:, 1]; y = m[1]+q[:, 0]; e = np.hypot(x, y)/r; return np.stack([x, y, H-.015*np.clip(1-e*e, 0, 1)-.0033+q[:, 2]], 1)
    P.append(Part('box', (.048, .022, .009), key, 340, wood=WOOD, tone=(.42, .05), edge=.0014, cracks=0, dents=2, segs=8, cross=2, rough=.12, wander=0)); return P
