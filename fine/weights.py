"""Loom weights of fired clay on their cord, lying in a heap as they were taken down."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CLAY, CAGE = 'wood_planks', 0, True, .006
BEAM = 'beam' in AGE.get('looks', ())          # weights_beam = the balance itself
if BEAM: FOOT, CAGE, AGE['metal'] = .04, .012, ((.30, .165, .055), (.050, .078, .052), (.46, .29, .11), (.56, .37, .14))
def parts():
    if BEAM: return beam()
    l = Life(126); l.add(GRIME, lambda w, n: .5*np.clip(noise(w, 25, 2)*1.8, 0, 1)).add(DARK, lambda w, n: .4*np.clip(noise(w, 14, 3)*1.6, 0, 1))
    for _ in range(40): l.knock((l.R.uniform(-.2, .2), l.R.uniform(-.1, .1), l.R.uniform(0, .05)), l.R.uniform(.006, .012), .0016)
    B = Bench(126, l); P = []; ends = []; R = np.random.default_rng(126)
    sq = lambda th, t: 1/np.maximum((np.abs(np.cos(th))**6+np.abs(np.sin(th))**6)**(1/6), .1)*(1-.48*np.clip(t, 0, 1))
    for i, (x, y, a) in enumerate(((-.17, -.04, .3), (-.08, .05, -1.1), (.01, -.06, 2.2), (.09, .03, .9), (.18, -.03, -2.4), (-.02, .11, 1.6), (.15, .10, -.4))):
        d = np.array((math.cos(a), math.sin(a), -.14)); d /= np.linalg.norm(d); s = np.array((-math.sin(a), math.cos(a), 0)); L = .085*R.uniform(.9, 1.08); o = np.array((x, y, .03))
        q = B.add(Part('cyl', (L, .030), at(d, s, np.cross(d, s), o), 1261+i, mat='clay', tone=(R.uniform(.8, 1.05), R.uniform(.1, .5)), life=l, shape=sq, edge=.007, around=40, segs=8, rings=3, cracks=0, dents=8)); settle(q)
        e = o+d*L*.40; ends.append(e)
    pts = [(-.26, .02, .003)]
    for i, e in enumerate(ends[:5]): pts += [(e[0]-.012, e[1]+.012, e[2]+.012), (e[0], e[1], e[2]+.024), (e[0]+.012, e[1]-.012, e[2]+.012), ((e[0]+ends[(i+1) % 5][0])/2, (e[1]+ends[(i+1) % 5][1])/2+.02, .003)]
    B.add(Rope(np.array(soft(pts, 3)), .0028, 1270, .9)); return B.P

def beam():
    """an equal-arm balance: a post on a cross foot, an iron-hung wooden beam, two bronze dishes on three cords each"""
    l = Life(141); l.ground(.05, .8).rub([(-.03, 0, .50), (.03, 0, .62)], .06, .9).add(DARK, lambda w, n: .55*np.clip(noise(w, 30, 3)*1.8, 0, 1))
    l.add(GRIME, lambda w, n: .5*np.clip(noise(w, 17, 4)*1.7, 0, 1)*(w[:, 2] < .45)); l.rub([(-.36, -.10, .19), (-.25, -.12, .19)], .05, 1.0).rub([(.24, -.12, .25), (.37, -.09, .25)], .05, .9)
    B = Bench(141, l); P = []; H = .84                                                   # H = the pivot
    for a in (0, math.pi/2):
        d = np.array((math.cos(a), math.sin(a), 0)); B.board((.40, .075, .045), d*0+(0, 0, .0225+.0012*a), d, np.cross((0, 0, 1.), d), tool='adze', dents=10, edge=.006)
    B.pole((0, 0, .02), (0, .0, .93), .030, .022, .004, 3, around=24, segs=20, tone=(.62, .12))                           # the post
    for a in range(4):
        d = np.array((math.cos(a*math.pi/2), math.sin(a*math.pi/2), 0)); B.pole(d*.155+(0, 0, .035), d*.018+(0, 0, .20), .016, .015, .001, 1, around=12, segs=6, tone=(.7, .1))
    B.pole((0, .01, .905), (0, -.085, .915), .017, .012, .001, 1, around=16, segs=8, tone=(.75, .1))                       # the arm that carries the ring
    t = np.linspace(0, 2*math.pi, 26); B.iron(list(np.stack([t*0, -.066+.017*np.sin(t), .893+.027*np.cos(t)], 1)), (1, 0, 0), .006, .006, segs=40)
    tip = .045                                                                            # the left dish hangs a little lower: something lies on it
    y = -.066; L = .33
    B.pole((-L, y, H-tip), (L, y, H+tip), .0115, .0115, .001, 0, around=18, segs=30, tone=(.82, .06), edge=.002)          # one beam, its middle bound in metal
    m = np.linspace(-.030, .030, 5); B.iron(list(np.stack([m, m*0+y, H+m*tip/L], 1)), (0, 0, 1), .027, .027, segs=8, edge=.006)
    B.iron([(0, y, H-.012), (0, y, H+.030)], (1, 0, 0), .011, .011, segs=5)
    for s in (-1, 1):
        a = np.linspace(0, 1.65*math.pi, 30); rr = .024*(1-a/(2.6*math.pi)); e = np.array((s*L, y, H+s*tip))        # the ends curl like water
        B.iron(list(e+np.stack([s*(rr*np.sin(a)-.004), a*0, rr*np.cos(a)-.024], 1)), (0, 1, 0), lambda q: .010-.006*q, lambda q: .0085-.005*q, segs=36)
        end = e+np.array((0, 0, -.046)); z = e[2]-.60; R = .125
        O = soft([(.034, 0), (.070, .004), (.102, .014), (.120, .027), (R+.003, .034)], 3)
        off = np.array((e[0], y, z))
        P.append(Lathe(O, .0042, .0044, 1410+s, (1, .8), l, mat='iron', segs=(16, 12), around=56, ridges=.00008, pitch=.006, form=lambda p, off=off, s=s: p+off+np.stack([p[:, 0]*0, p[:, 0]*0, -.0035*np.exp(-(((p[:, 0]-.10*s)**2+(p[:, 1]+.05)**2)/.025**2))*(p[:, 2] > .02)], 1)))
        knot = e+np.array((0, 0, -.075))
        P.append(Rope(np.array([e+(0, 0, -.040), knot]), .0040, 1420+s, .75))
        for k in range(3):
            a = math.pi/2+2*math.pi*k/3; foot = off+np.array((math.cos(a)*(R-.001), math.sin(a)*(R-.001), .033))
            P.append(Rope(np.array([knot+(math.cos(a)*.0022, math.sin(a)*.0022, .002*k), (knot+foot)/2+(0, 0, -.002), foot]), .0028, 1430+k+3*s, .8))
    P.append(Part('cyl', (.030, .031), at((0, 0, 1.), (1, 0, 0), (0, 1., 0), (-L-.01, y-.01, H-tip-.60+.021)), 1440, mat='iron', life=l, around=22, edge=.004, cracks=0))      # a weight left in the low dish
    return P+B.P
