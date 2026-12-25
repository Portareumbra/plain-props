"""A three-legged stool: a hewn round seat worn hollow, legs set through it and wedged, three rungs."""
import math, numpy as np
from fine import Part, at
WOOD, FOOT = 'wood_planks', .045
def parts():
    R = np.random.default_rng(23); u = lambda a, b: float(R.uniform(a, b)); H, r, T = .44, .168, .046; P = []; z0 = H-T/2
    def seat(p): q = np.hypot(p[:, 1], p[:, 2])/r; d = .015*np.clip(1-q*q, 0, 1)*np.clip(p[:, 0]/T*2, 0, 1); s = .10*np.clip(q-.62, 0, 1)*r*np.clip(-p[:, 0]/T*2, 0, 1); return np.stack([p[:, 1], p[:, 2], z0+p[:, 0]-d+s], 1)
    P.append(Part('cyl', (T, r), seat, 300, wood=WOOD, mat='plank', strip=5, tone=(.80, .08), edge=.010, around=72, rings=5, segs=2, shape=lambda th, t: 1+.022*np.cos(2*th+.7)+.010*np.cos(5*th)+.005*np.cos(11*th+2), dents=44, cracks=3, rough=1.0))
    octa = lambda ta: (lambda th, t: (.94+.075*(math.cos(math.pi/8)/np.cos((th % (math.pi/4))-math.pi/8)-.96)/.04*.5)*(1-ta*np.abs(t-.42)**1.4)); feet = []
    for i in range(3):
        a = 2*math.pi*i/3+.35; o = np.array([.62*r*math.cos(a), .62*r*math.sin(a), 0]); foot = np.array([1.12*r*math.cos(a), 1.12*r*math.sin(a), 0.]); top = o+(0, 0, H-.0070); d = top-foot; L = float(np.linalg.norm(d)); d /= L; x = np.cross((0, 0, 1.), d); x /= np.linalg.norm(x); y = np.cross(d, x); feet.append((foot, top))
        def warp(p, f=at(d, x, y, (foot+top)/2, u(-.002, .002), 0, L)): q = f(p); q[:, 2] = np.maximum(q[:, 2], .0002*0+0); return q
        P.append(Part('cyl', (L, .0205), warp, 310+i, wood=WOOD, tone=(u(.62, .95), u(0, .18)), shape=octa(.42), edge=.003, around=16, segs=7, dents=14, rough=.45))
        P.append(Part('box', (.030, .0045, .014), at((math.cos(a+1.2), math.sin(a+1.2), 0), (-math.sin(a+1.2), math.cos(a+1.2), 0), (0, 0, 1), top+(0, 0, -.0050)), 320+i, wood=WOOD, tone=(.55, .1), edge=.0008, cracks=0, dents=1, segs=1, rough=.05))
    for i, (h1, h2) in enumerate(((.155, .150), (.200, .205), (.250, .245))):
        (a0, a1), (b0, b1) = feet[i], feet[(i+1) % 3]; p = a0+(a1-a0)*h1/H; q = b0+(b1-b0)*h2/H; d = q-p; L = float(np.linalg.norm(d)); d /= L; x = np.cross((0, 0, 1.), d); x /= np.linalg.norm(x); y = np.cross(d, x)
        P.append(Part('cyl', (L, .0118), at(d, x, y, (p+q)/2, .002, 0, L), 330+i, wood=WOOD, tone=(u(.7, 1.05), u(0, .2)), shape=octa(.9), edge=.002, around=12, segs=5, dents=6, rough=.7))
    return P
