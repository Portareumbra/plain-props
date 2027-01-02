"""A wooden mortar hollowed from one trunk, with its long pestle standing in it."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, BARK, CAGE = 'wood_planks', .05, False, .016
MILL = 'mill' in AGE.get('looks', ())          # mortar_mill = the hand mill with hopper and lever
STONE = MILL
if MILL: FOOT, CAGE = .06, .014
H, r = .50, .19
def parts():
    if MILL: return mill()
    l = Life(116); l.ground(.08, .9).rub([(-.10, -.02, H), (.10, -.02, H)], .09, .7).add(WEAR, lambda w, n: .8*np.clip(1-np.abs(np.hypot(w[:, 0], w[:, 1])-.10)/.05, 0, 1)*(w[:, 2] > H-.15)*np.clip(.5+noise(w, 30, 3), 0, 1))
    l.add(DARK, lambda w, n: .7*(np.hypot(w[:, 0], w[:, 1]) < .12)*np.clip((H-.08-w[:, 2])/.05, 0, 1)*(w[:, 2] > .2))
    for a in (.7, 2.9, 4.4): d = np.array([math.cos(a), math.sin(a), 0]); l.split(d*r*.98+(0, 0, H), d*r*.98+(0, 0, H-l.R.uniform(.12, .24)), .0022, .012, d); l.split(d*r+(0, 0, H), d*r*.68+(0, 0, H), .0018, .010, (0, 0, 1))
    B = Bench(116, l)
    def hollow(p): o = p.copy(); e = np.hypot(p[:, 1], p[:, 2])/r; top = np.clip((p[:, 0]/H-.40)*12, 0, 1); o[:, 0] -= .24*np.clip(1-(e/.70)**4, 0, 1)*top; return o
    B.add(up(r, H, 0, 1161, l, wood=WOOD, tone=(.80, .20), form=hollow, edge=.010, around=56, segs=10, rings=14, dents=18, rough=1.3, shape=lambda th, t: (1-.17*np.exp(-((t-.45)/.20)**2))*(1+.020*np.cos(3*th+1))))
    a, b = np.array((.01, 0, H-.22)), np.array((.19, .05, 1.12)); d = (b-a)/np.linalg.norm(b-a); x = np.cross(d, (0, 1., 0)); x /= np.linalg.norm(x); L = float(np.linalg.norm(b-a))
    B.add(Part('cyl', (L, .036), at(d, x, np.cross(d, x), (a+b)/2), 1162, mat='side', life=l, tone=(.85, .10), around=28, segs=34, edge=.012, cracks=1, shape=lambda th, t: (1-.48*np.exp(-((t-.55)/.20)**4))*(1+.012*np.cos(2*th))))
    l.rub([tuple(a+d*L*.48), tuple(a+d*L*.64)], .045, 1.0); return B.P

def mill():
    """a hopper mill: two upright slabs, the flat lower stone, the upper stone with its trough and slit, a long lever on a post"""
    from stone import rock
    top, U = .68, .82                                      # top of the lower and of the upper stone
    l = Life(131); l.ground(.06, .9)
    l.add(BLEACH, lambda w, n: np.clip(n[:, 2]*2.5-.9, 0, 1)*(np.abs(w[:, 2]-top) < .04)*np.clip(1.0+1.3*noise(w, 11, 7)+.4*noise(w, 60, 8), 0, 1))       # flour round the upper stone
    l.add(BLEACH, lambda w, n: .45*np.clip(n[:, 2], 0, 1)*(w[:, 2] > U-.12)*np.clip(noise(w, 22, 9)*1.8, 0, 1))
    l.add(GRIME, lambda w, n: .6*np.clip((.45-w[:, 2])/.3, 0, 1)*np.clip(.4+noise(w, 9, 10)*1.5, 0, 1))
    for i in range(7):                                      # arcs dragged into the lower stone where the upper one travels
        x = (-1, 1)[i % 2]*(.255+.011*(i//2)); l.scratch((x, -.18+.02*i, top), (x+(-1, 1)[i % 2]*.012, .16-.01*i, top), .0016, .0009, (0, 0, 1), .012)
    l.knock((.235, -.20, U), .040, .011).knock((-.34, -.25, top), .030, .012).split((.14, -.20, U-.01), (.115, -.20, U-.135), .0015, .008, (0, -1, 0))
    l.rub([(.62, 0, .818), (.80, 0, .818)], .06, 1.0).add(DARK, lambda w, n: .75*np.clip((w[:, 0]-.56)/.08, 0, 1)*np.clip(.6+noise(w, 40, 11), 0, 1)*(w[:, 2] > .7))
    l.rub([(-.74, 0, .818), (-.80, 0, .818)], .05, .8)
    P = [rock((.13, .44, .585), (x, 0, .290), 1310+i, l, cuts=10, deep=(.84, .99), lump=.055, flat=((2, -1), (2, 1)), tone=.86, grey=.30, grid=.07, tool='peck') for i, x in enumerate((-.20, .20))]
    P.append(rock((.70, .52, .115), (0, 0, top-.0565), 1312, l, cuts=7, deep=(.93, .995), lump=.018, flat=((2, 1), (2, -1)), upright=True, tone=1.0, grey=.10, grid=.035, tool='peck', edge=.014))
    H, W, D, T = .235, .205, .14, U-top                     # half sizes of the upper stone, its height
    def hop(q):
        o = q.copy(); x, y, z = q[:, 0], q[:, 1], q[:, 2]; up = z > T/2-.012
        k = np.clip(np.minimum((.150-np.abs(x))/.105, (.130-np.abs(y))/.105), 0, 1); o[:, 2] -= up*.082*k                                   # the trough
        o[:, 2] -= up*.040*np.clip((.022-np.abs(x))/.008, 0, 1)*np.clip((.095-np.abs(y))/.010, 0, 1)*(k > .4)                              # the slit
        o[:, 2] -= up*.030*np.clip((.042-np.abs(y))/.014, 0, 1)*(np.abs(x) > .150)                                                        # seats of the lever
        front = y < -W+.02; wave = np.abs(z-.002-.012*(1+.4*np.sin(x*37+1))*np.sin(x*2*math.pi/.082+.9*np.sin(x*23))); o[:, 1] += front*.0048*np.clip((.0068-wave)/.004, 0, 1)*(np.abs(x) < H-.045)   # the running wave
        return o
    up = rock((2*H, 2*W, T), (0, 0, top+T/2-.001), 1313, l, cuts=6, deep=(.95, .998), lump=.010, flat=((2, 1), (2, -1), (1, -1)), upright=True, tone=1.14, grey=.04, grid=.0085, edge=.012, tool='peck', press=hop)
    up.lines = {0: [-.150, -.045, -.022, -.018, -.014, .014, .018, .022, .045, .150], 1: [-.130, -.095, -.090, -.085, .085, .090, .095, .130]}
    P.append(up)
    B = Bench(131, l)
    B.pole((-.815, 0, U-.004), (.80, 0, U-.004), .027, .0235, .006, 4, around=24, segs=40, tone=(.78, .10))                # the lever
    B.pole((-.78, .058, 0), (-.775, .056, .905), .042, .036, .003, 3, around=20, segs=16, tone=(.55, .25), dents=14)
    B.pole((-.78, -.054, 0), (-.776, -.052, .885), .038, .034, .003, 2, around=20, segs=16, tone=(.62, .22), dents=12)
    B.pole((-.778, -.095, U+.026), (-.778, .10, U+.026), .012, .011, 0, 0, around=12, segs=4, tone=(.9, .1))              # the peg over the lever
    B.pole((-.778, -.09, U-.043), (-.778, .095, U-.043), .017, .016, 0, 0, around=12, segs=4, tone=(.6, .2))              # the rest under it
    B.pole((.72, -.085, U-.002), (.72, .085, U-.002), .016, .015, 0, 0, around=14, segs=6, tone=(.72, .1))                # the cross grip
    return P+B.P
