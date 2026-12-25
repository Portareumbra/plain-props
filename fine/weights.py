"""Loom weights of fired clay on their cord, lying in a heap as they were taken down."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CLAY, CAGE = 'wood_planks', 0, True, .006
def parts():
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
