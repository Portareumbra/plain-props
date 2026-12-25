"""A fish trap of willow rods, stood on its wide end to dry, with its funnel and a carrying cord."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CAGE = 'wood_planks', 0, .012
H, NS = .62, 30
rad = lambda h, a: np.interp(h, [0, .05, .16, .32, .46, .55, .62], [.170, .180, .185, .155, .105, .060, .040])*(1+.012*np.cos(2*a))
def parts():
    l = Life(121); l.add(DARK, lambda w, n: .8*np.clip(noise(w, 7, 2)*1.4+.3*(1-w[:, 2]/.3), 0, 1)).add(GRIME, lambda w, n: .7*np.clip(1-w[:, 2]/.07+.7*noise(w, 18, 4), 0, 1)).sun((.3, -.7, .6), .6).rub([(.04, 0, .60), (-.04, 0, .60)], .05, .9)
    R = np.random.default_rng(121); rr, amp = .0030, .0036; w = amp+rr+.0006; zs = (0, .02, .05, .10, .16, .24, .32, .39, .46, .51, .55, .59, H)
    O = soft([(float(rad(h, 0))+w, float(h)) for h in zs], 2); S = Lathe(O, 2*w-.001, .008, 1211, (1, .9), l, 'straw', segs=(34, 8), around=48, back=.6)
    V = Lathe([(r-w-.0002, z) for r, z in O], .0010, .006, 1212, (.5, .9), l, 'straw', void=True)
    hs = np.concatenate([np.arange(.010, .13, 2*rr*1.1), np.arange(.14, .50, .015), np.arange(.50, H-.008, 2*rr*1.0)]); A = weave(rad, hs, NS, rr, amp, R)
    A += [(np.stack([rad(h, a)*np.cos(a), rad(h, a)*np.sin(a), h], 1), .0040) for a in (2*math.pi*np.arange(NS)/NS) for h in [np.linspace(.002, H, 46)]]
    a = np.linspace(0, 2*math.pi, 500)
    for z, q in ((.006, .0085), (H-.004, .0070)): A += braid(np.stack([rad(z, a)*np.cos(a), rad(z, a)*np.sin(a), a*0+z], 1), q, int(z*100))
    for i in range(26): b = 2*math.pi*i/26; z = np.linspace(0, .15, 30); r = rad(0, b)*(1-z/.15*.62)-.012; A.append((np.stack([r*math.cos(b), r*math.sin(b), z+.004], 1), .0032))
    S.over = [Strands(A, 1213, (1, .9), l), V]; P = [S]
    t = np.linspace(0, math.pi, 30); P.append(Rope(np.stack([.042*np.cos(t), t*0, H-.004+.075*np.sin(t)], 1), .0065, 1215, .8)); return P
