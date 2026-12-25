"""A round willow basket: woven wall, plaited rim and foot, two bow handles."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid
WOOD, FOOT, CAGE = 'wood_planks', 0, .012
H, NS = .235, 28
ob = lambda a: 1+.016*np.cos(2*a+.6)+.008*np.cos(3*a)
rad = lambda h, a: (.150+.062*np.sin(np.clip(h/H, 0, 1)*1.75)-.004*np.clip(h/H, 0, 1)**4)*ob(a)
def life():
    L = Life(61); r = lambda w: np.hypot(w[:, 0], w[:, 1])
    for a in (-1, 1): L.rub([(a*.215, -.06, H+.055), (a*.215, .06, H+.055)], .05, 1.0)                                                                                                       # 1
    L.add(DARK, lambda w, n: .75*np.clip(1-w[:, 2]/.05+.6*noise(w, 14, 3), 0, 1)).add(GRIME, lambda w, n: .8*np.clip(1-w[:, 2]/.03+.7*noise(w, 18, 4), 0, 1))                                          # 2
    return L.sun((.2, -.6, 1), .55).add(DARK, lambda w, n: .6*np.clip(noise(w, 7, 6)*1.6-.2, 0, 1)*(r(w) < .19)*(w[:, 2] < .1))                                                              # 3
def parts():
    l = life(); R = np.random.default_rng(61); rr, amp = .0033, .0042; w = amp+rr+.0006
    O = soft([(.140, 0), (.158, .004), (.160, .016)]+[(float(rad(h, 0)/ob(0))+w, h) for h in np.linspace(.03, H-.014, 9)]+[(float(rad(H, 0)/ob(0))+w+.004, H-.004), (float(rad(H, 0)/ob(0))+w+.001, H+.008)], 2)
    f = lambda p: p*np.stack([ob(np.arctan2(p[:, 1], p[:, 0])), ob(np.arctan2(p[:, 1], p[:, 0])), np.ones(len(p))], 1)
    S = Lathe(O, 2*w-.001, .016, 611, (1, .85), l, 'straw', f, segs=(20, 9), around=44, back=.7); M = [(r-w-.0002, z) for r, z in O]; V = Lathe(M, .0010, .0085, 612, (1, .85), l, 'straw', f, void=True); hs = np.arange(.016, H-.004, 2*rr*.93); A = weave(rad, hs, NS, rr, amp, R)
    A += [(np.stack([rad(h, a)*np.cos(a), rad(h, a)*np.sin(a), h], 1), .0040) for a in (2*math.pi*np.arange(NS)/NS) for h in [np.linspace(.004, H, 40)]]
    g = lambda a: np.stack([(rad(H, a)+.001)*np.cos(a), (rad(H, a)+.001)*np.sin(a), H+.0015+a*0], 1); a = np.linspace(0, 2*math.pi, 520); A += braid(g(a), .0098, 1); g0 = np.stack([(.150*ob(a))*np.cos(a), .150*ob(a)*np.sin(a), a*0+.0085], 1); A += braid(g0, .0080, 2)
    for z in (.013,):          # the bottom: a cross of rods, woven in the round
        for i in range(9): b = math.pi*i/9; t = np.linspace(-.145, .145, 40); A.append((np.stack([t*math.cos(b), t*math.sin(b), t*0+z], 1), .0036))
        for k, r0 in enumerate(np.arange(.012, .146, .0063)): b = np.linspace(0, 6.4, 40+int(r0*2200)); A.append((np.stack([r0*np.cos(b), r0*np.sin(b), z+.0032*np.cos(9*b+(k % 2)*math.pi)], 1), .0032))
    S.over = [Strands(A, 613, (1, .85), l), V]; P = [S]
    for s in (-1, 1):
        t = np.linspace(0, math.pi, 60); C = np.stack([s*(rad(H, 0)-.004+.012*np.sin(t)), -.075*np.cos(t), H-.030+.090*np.sin(t)**.8], 1); q = Rope(C, .0098, 620+s); q.mat = 'straw'; q.tone = (1, .85); q.life = l; q.over = [Strands(braid(C, .0100, 3+s, pitch=8), 622+s, (1, .85), l)]; P.append(q)
    return P
