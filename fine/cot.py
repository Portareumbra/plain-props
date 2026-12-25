"""A sleeping frame: four legs, four rails and a bed of crossed rope."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CAGE = 'wood_planks', .04, .008
X, Y, H = 1.90, .86, .40
def parts():
    l = Life(124); l.ground(.07, .8).rub([(-.3, -Y/2, H), (.3, -Y/2, H)], .09, .9, .0005).add(DARK, lambda w, n: .4*np.clip(noise(w, 4, 2)*1.6, 0, 1)*(w[:, 2] > H-.04))
    B = Bench(124, l, WOOD, (.7, .92), (.05, .2))
    for a in (-1, 1):
        for b in (-1, 1):
            hh = .60 if a < 0 else .47; q = B.add(up(.036, hh, 0, 1240+a*3+b, l, xy=(a*X/2, b*Y/2), around=24, segs=26, edge=.008, tone=(.68, .1), cracks=1, shape=lambda th, t, hh=hh: np.interp(t*hh, [0, .02, .06, .09, .30, .34, .44, .47, .53, .57, .60], [.72, .90, .62, .86, .80, 1.0, 1.0, .72, .62, .92, .55]) if hh > .5 else np.interp(t*hh, [0, .02, .06, .09, .30, .34, .44, .47], [.72, .90, .62, .86, .80, 1.0, 1.0, .72])))
    for b in (-1, 1): B.board((X-.04, .085, .042), (0, b*Y/2, H-.02), (1, 0, 0), (0, 0, 1), segs=30, edge=.008)
    for a in (-1, 1): B.board((Y-.04, .085, .042), (a*X/2, 0, H-.02), (0, 1, 0), (0, 0, 1), segs=16, edge=.008)
    sag = lambda x, y: H+.012-.045*(1-(2*x/X)**2)*(1-(2*y/Y)**2)
    for k, x in enumerate(np.linspace(-X/2+.09, X/2-.09, 17)):
        y = np.linspace(-Y/2+.012, Y/2-.012, 40); z = sag(x, y)+.0060*np.cos(np.arange(40)/39*13*math.pi+k*math.pi); z[[0, -1]] = H+.012; L = [(x, -Y/2-.026, H-.02), (x, -Y/2-.018, H+.022)]+list(zip([x]*40, y, z))+[(x, Y/2+.018, H+.022), (x, Y/2+.026, H-.02)]; B.add(Rope(np.array(L), .0068, 1250+k, .95))
    for k, y in enumerate(np.linspace(-Y/2+.09, Y/2-.09, 8)):
        x = np.linspace(-X/2+.012, X/2-.012, 90); z = sag(x, y)-.0060*np.cos(np.arange(90)/89*18*math.pi+k*math.pi); z[[0, -1]] = H+.012; L = [(-X/2-.026, y, H-.02), (-X/2-.018, y, H+.022)]+list(zip(x, [y]*90, z))+[(X/2+.018, y, H+.022), (X/2+.026, y, H-.02)]; B.add(Rope(np.array(L), .0068, 1280+k, .9))
    for q in B.P:
        if isinstance(q, Rope): q.gstep = .024
    return B.P
