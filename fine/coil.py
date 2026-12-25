"""A coil of thick rope lying on the ground, its end thrown over it."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid
WOOD, FOOT = 'wood_planks', 0
CAGE = .004          # the turns touch: from 10 mm the bake sees the neighbour's back
r = .0135
def parts():
    R = np.random.default_rng(65); L = Life(65).add(GRIME, lambda w, n: .8*np.clip(1-w[:, 2]/.035+.8*noise(w, 9, 3), 0, 1)).add(BLEACH, lambda w, n: .75*np.clip((w[:, 2]-.05)/.05+.6*noise(w, 7, 4), 0, 1)).add(DARK, lambda w, n: .6*np.clip(noise(w, 5, 6)*1.8-.2, 0, 1)); pts = []; n = 72; lay = [(5, .150, 1), (4, .163, -1), (4, .150, 1), (3, .165, -1)]; z = r
    for k, (m, r0, d) in enumerate(lay):
        rs = r0+np.arange(m)*2.06*r; rs = rs if d > 0 else rs[::-1]
        for i, q in enumerate(rs):
            for t in range(n): f = t/n; nx = rs[i+1] if i+1 < m else q; e = np.clip((f-.8)/.2, 0, 1); up = e*(1.80*r if i+1 == m and k < 3 else 0); a = 2*math.pi*f+k*.3; w = 1+.018*math.sin(2*a+k*1.3)+.012*math.sin(3*a+i); pts.append(((q+(nx-q)*e)*math.cos(a)*w*1.03, (q+(nx-q)*e)*math.sin(a)*w*.97, z+up+.0012*math.sin(3*a+i*2)*(k > 0)))
        z += 1.80*r
    p = np.array(pts); e = p[-1]; a = 2*math.pi*.999+.9; o = np.array([math.cos(a), math.sin(a), 0]); g = np.array([-o[1], o[0], 0]); u = lambda s, h: tuple(o*s+g*(.05+(s-.17)*.6)+np.array([0, 0, h])); tail = soft([tuple(e), u(.19, z-.4*r), u(.225, z-.2*r), u(.262, z-1.6*r), u(.300, 2.3*r), u(.330, r*1.02), u(.40, r*1.0), u(.46, r*1.0)], 3)[1:]
    q = Rope(np.vstack([p, tail]), r, 650, 1.0); q.life = L; w = Rope(turns(tuple(tail[-9]), (0, 0, r+.0022), tuple(np.cross((0, 0, 1.), (tail[-8]-tail[-10])/np.linalg.norm(tail[-8]-tail[-10]))*(r+.0022)), 5, tuple((tail[-8]-tail[-10])/np.linalg.norm(tail[-8]-tail[-10])*.0050), 1.0, 14), .0024, 651, .8); return [q, settle2(w)]
def settle2(w): w.line[:, 2] += max(0, .0024-w.line[:, 2].min()); return w
