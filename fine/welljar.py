"""A clay well bucket with two ears, a rope bail and the rope lying in a coil beside it."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CLAY, CAGE = 'wood_planks', .05, True, .008
H = .30
def parts():
    l = Life(103); l.runs(H-.01, .22, .7, 34, DARK).ground(.07, .9).add(DARK, lambda w, n: .65*np.clip(1-w[:, 2]/(.13+.03*noise(w, 9, 2)), 0, 1)).add(BLEACH, lambda w, n: .45*np.exp(-((w[:, 2]-.14)/.02)**2)*np.clip(noise(w, 30, 4)*1.8+.3, 0, 1))
    for _ in range(14): a = l.R.uniform(-3.1, 3.1); z = l.R.uniform(.05, .28); r = .115; l.knock((r*math.cos(a), r*math.sin(a), z), l.R.uniform(.006, .014), .0012)
    O = soft([(.085, 0), (.092, .008), (.110, .09), (.122, .20), (.116, .27), (.120, .285), (.130, .292), (.130, H)], 3)
    P = [Lathe(O, .011, .018, 1031, (.90, .22), l, segs=(24, 11), around=44, bands=((.235, .246),), chips=((1.2, 'rim', .018), (-2.2, 'rim', .010), (.3, 'foot', .015)))]
    for a in (-1, 1): handle(P, [(a*.116, -.030, .268), (a*.150, -.020, .268), (a*.152, .020, .268), (a*.116, .030, .268)], .0095, 1032+a, l, side=(0, 0, 1.))
    t = np.linspace(0, math.pi, 40); q = Rope(np.stack([.140*np.cos(t), t*0, .268+.150*np.sin(t)**.85], 1), .0080, 1035, 1.0); P.append(q)
    for a in (-1, 1): P.append(Rope(turns((a*.140, 0, .290), (.0105, 0, 0), (0, .0105, 0), 2, (0, 0, .011), 1.0, 20), .0040, 1036+a, .8))
    pts = []; n = 60
    for k in range(5):
        r0 = .085-.004*(k % 2)
        for i in range(n): f = i/n; a = 2*math.pi*f; r = r0+.012*(k % 3-1)*(1-f)+.012*((k+1) % 3-1)*f; pts.append((.30+r*math.cos(a), r*math.sin(a)*1.08, .0085+k*.0055+.004*math.sin(a*2+k)*(k > 0)))
    pts += [(.385+.02*i/10, .02*i/10, .030-.022*i/10) for i in range(11)]
    P.append(Rope(np.array(pts), .0080, 1038, .9)); return P
