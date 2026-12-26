"""A tree stump with its roots, cut long ago."""
import math, numpy as np
from fine import AGE, Part, Life, at, noise, stick, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
WOOD, FOOT, BARK, CAGE = 'wood_planks', .04, True, .014
def parts():
    R = np.random.default_rng(53); u = lambda a, b: float(R.uniform(a, b)); H, r = .38, .21; U = (0, 0, 1)
    L = Life(53); L.ground(.14, 1.0); L.add(BLEACH, lambda p, n: .8*np.clip((p[:, 2]-H+.05)/.02+.4*noise(p, 14, 2), 0, 1)*np.clip(n[:, 2]*2, 0, 1))
    L.add(GRIME, lambda p, n: .7*np.clip(1-np.hypot(p[:, 0], p[:, 1])/r*1.6+.5*noise(p, 16, 3), 0, 1)*(p[:, 2] > H-.06)); L.add(DARK, lambda p, n: .7*np.clip(1-p[:, 2]/.16+.5*noise(p, 15, 4), 0, 1))
    for a in (.4, 1.7, 2.9, 4.2, 5.5): L.split((0, 0, H), (r*math.cos(a)*u(.7, 1.0), r*math.sin(a)*u(.7, 1.0), H), u(.0024, .0045), .02, U)
    for _ in range(40): a = u(0, 6.3); L.knock((r*math.cos(a), r*math.sin(a), H-u(0, .05)), u(.010, .028), u(.003, .009))
    def top(p): o = p.copy(); w = np.clip(p[:, 0]/H*4-1, 0, 1); o[:, 0] += w*(.035*p[:, 2]/r+.012*noise(p, (1, 14, 14), 5)); return o
    P = [Part('cyl', (H, r), at((0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 0, H/2)), 5300, wood=WOOD, tone=(.85, .35), life=L, form=top, bark=lambda th, t: np.clip((.97-t)*60, 0, 1), edge=.008, around=96, segs=8, rings=5, dents=24, rough=1.2,
             shape=lambda th, t: 1+.04*np.cos(2*th+.4)+.03*np.cos(5*th+2)+.30*np.clip(1-t*2.6, 0, 1)**2*(np.clip(np.cos(5*th+.9), 0, 1)**2+.15))]
    def root(a0, a1, z0, far, r0, r1, seed, drop, tone):
        """from the trunk out and down: it dips fast, runs along the ground and goes into it, thinning; never an open end above the ground"""
        q = stick(a0, a1, r0, r1, seed, .022, 6, bark=lambda th, t: np.clip((.9-t)*5, 0, 1), wood=WOOD, tone=(tone, .45), life=L, around=20, segs=10)
        q.warp = lambda p, f=q.warp, s=q.size[0]: np.stack([(w := f(p))[:, 0], w[:, 1], np.maximum(w[:, 2]-drop*np.sin(math.pi*np.clip(p[:, 0]/s+.5, 0, 1))*.85, .0)], 1)
        P.append(q)
    for i in range(5):
        a = (-.9+2*math.pi*i)/5+u(-.12, .12); d = np.array([math.cos(a), math.sin(a), 0]); rr = u(.075, .095); far = u(.42, .56); side = np.array([-d[1], d[0], 0])
        e = d*far+side*u(-.09, .09)
        root(d*r*.35+(0, 0, .14), e+(0, 0, .006), .14, far, rr, rr*.14, 5310+i, .042, u(.55, .72))
    return P
