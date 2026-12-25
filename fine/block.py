"""A chopping block with split firewood and chips."""
import math, numpy as np
from fine import Part, Life, at, noise, cloven, settle, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
WOOD, FOOT, BARK, CAGE = 'wood_planks', .05, True, .014
H, r = .43, .185
def parts():
    R = np.random.default_rng(9); u = lambda a, b: float(R.uniform(a, b)); L = Life(16); U = (0, 0, 1); q = lambda w: np.hypot(w[:, 0]-.01, w[:, 1]+.02)/r; top = lambda w, n: (w[:, 2] > H-.035)*np.clip(n[:, 2]*2, 0, 1)*(np.hypot(w[:, 0], w[:, 1]) < r*1.15)
    L.add(BLEACH, lambda w, n: .75*np.clip(q(w)*1.6-.55+.4*noise(w, 14, 2), 0, 1)*top(w, n)); L.add(WEAR, lambda w, n: .8*np.clip(1.15-q(w)*1.7+.4*noise(w, 18, 3), 0, 1)*top(w, n))                                          # 1
    for _ in range(64): a = u(0, 6.3) if u(0, 1) < .35 else 1.0+float(R.normal(0, .28)); m = np.array([.01+float(R.normal(0, .055)), -.02+float(R.normal(0, .05)), H-.006]); h = u(.018, .060); d = np.array([math.cos(a), math.sin(a), 0]); L.scratch(m-d*h, m+d*h, u(.0009, .0020), u(.0015, .0048), U, float(R.normal(0, .001)), 6 if u(0, 1) < .55 else RAW, u(.5, 1))
    for a, l in ((.3, .15), (1.5, .10), (2.45, .16), (3.6, .09), (4.4, .13), (5.3, .17), (5.9, .07)):                                                                                                                       # 2
        d = np.array([math.cos(a), math.sin(a), 0]); L.split(d*r*1.05+(0, 0, H-.004), d*(r-l)+(.006, .004, H-.004), u(.0016, .0032), .014, U); L.split(d*r+(0, 0, H+.004), d*r+(.004, 0, H-l*1.6), u(.0014, .0028), .012, d)
    for _ in range(9): a = u(3.6, 6.0); L.knock((r*math.cos(a), r*math.sin(a), H-u(0, .02)), u(.010, .022), u(.004, .010))                                                                                                  # 3
    L.ground(.07, .9).add(DARK, lambda w, n: .7*np.clip(1.2-w[:, 2]/.07+.4*noise(w, 14, 5), 0, 1)*(np.hypot(w[:, 0], w[:, 1]) < r*1.25)); P = []
    side = lambda th, t: np.clip((.985-t)*60, 0, 1)*np.clip(1.6-3.2*np.exp(-((th+1.35)/.38)**2-((t-.72)/.20)**2), 0, 1)
    def bowl(p): o = p.copy(); e = np.hypot(p[:, 1], p[:, 2])/r; o[:, 0] -= .011*np.exp(-(e/.55)**2)*np.clip(p[:, 0]/H*4-1, 0, 1); return o
    P.append(Part('cyl', (H, r), at((0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 0, H/2)), 1000, wood=WOOD, tone=(.92, .3), life=L, form=bowl, bark=side, shape=lambda th, t: 1+.035*np.cos(2*th+.4)+.028*np.cos(3*th+2)+.012*np.cos(7*th)+.10*np.clip(1-t*4, 0, 1)**2*(1+.5*np.cos(4*th+1)), edge=.007, around=48, segs=8, rings=5, dents=10, rough=1.3))
    def billet(i, rr, kind, L0, lift, yaw, o, roll=0.0, tone=(1.18, .12)):
        if kind == 4: c = (-rr*.42, -rr*.42); cuts = [(math.pi, rr*.40), (-math.pi/2, rr*.40)]
        else: c = (0, -rr*.36); cuts = [(-math.pi/2, rr*.34)]
        sh, bk = cloven(rr, c, cuts); th = np.linspace(-math.pi, math.pi, 240); g = lambda t, s: sh(t, s)*(1+.030*np.sin(9*s+i)+.022*np.sin(21*s+3*t+i)); down = min((rr*g(th, t)*np.sin(th+roll)).min() for t in np.linspace(0, 1, 9))
        k, e = math.radians(yaw), math.radians(lift); d = np.array([math.cos(k)*math.cos(e), math.sin(k)*math.cos(e), math.sin(e)]); y = np.array([-math.sin(k), math.cos(k), 0]); z = np.cross(d, y); y2 = y*math.cos(roll)+z*math.sin(roll); z2 = -y*math.sin(roll)+z*math.cos(roll); o = np.array(o, float)
        if lift < 80: o[2] = -down*math.cos(e)-.0006+L0/2*math.sin(e)
        s = Life(60+i); s.ground(.012, .5)
        s.add(BLEACH, lambda w, n: .35*np.clip(.3+noise(w, 9, i), 0, 1)); f = at(d, y2, z2, o, u(-.006, .006), u(-7, 7), L0)
        for a in (-1, 1):
            for _ in range(1): v = f(np.array([[a*L0/2, rr*u(-.2, .3), rr*u(-.2, .2)]]))[0]; s.split(v, v-a*d*u(.05, .13), u(.0010, .0020), .007, y2)
        P.append(Part('cyl', (L0, rr), f, 1010+i, wood=WOOD, tone=tone, life=s, shape=g, bark=bk, edge=.004, around=26, segs=7, rings=2, dents=16, rough=1.4, form=lambda p, i=i, L0=L0: p+np.stack([np.sign(p[:, 0])*np.clip(np.abs(p[:, 0])/L0*8-3, 0, 1)*.007*noise(p*[0, 1, 1], 45, i), p[:, 0]*0, p[:, 0]*0], 1)))
    billet(0, .068, 2, .27, 90, 25, (.035, .02, H-.0085+.135)); billet(1, .078, 4, .34, 0, 12, (.02, -.315, 0), .5); billet(2, .070, 2, .36, 0, -38, (.40, -.17, 0), math.pi, (1.10, .2)); billet(3, .080, 4, .33, 0, 74, (-.335, -.10, 0), 2.6); billet(4, .066, 4, .35, 0, 28, (.40, .10, 0), .2, (1.25, .08)); billet(5, .072, 2, .32, 0, 100, (-.42, .19, 0), 0.0)
    for b in P[2:]: settle(b)
    for i in range(15):                                                                                                                                                                                                          # 6
        a = u(-2.9, .4); d = u(.23, .55); k = u(0, 3.1); s = (u(.025, .065), u(.010, .026), u(.003, .006)); x = (math.cos(k), math.sin(k), 0); P.append(Part('box', s, at(x, (-x[1], x[0], 0), U, (d*math.cos(a), d*math.sin(a), s[2]*.5+.0008), u(.001, .004), u(-12, 12), s[0]), 1040+i, wood=WOOD, tone=(u(1.1, 1.4), u(0, .2)), edge=.0008, cracks=0, dents=1, segs=2, rough=.5, wander=.002, fine=.8, form=lambda p, s=s, i=i: p*[1, 1, 1]-np.stack([p[:, 0]*0, np.sign(p[:, 1])*np.abs(p[:, 0]/s[0]*2)*s[1]*.28, p[:, 0]*0], 1)))
    for b in P[7:]: settle(b)
    return P
