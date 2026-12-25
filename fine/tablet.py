"""A two-leaf writing tablet with darkened wax fields, its cord and its bone-thin stylus."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CAGE = 'wood_planks', 0, .004
W, D = .125, .17
def parts():
    l = Life(128); U = (0, 0, 1)
    for a in (-1, 1):
        l.add(DARK, lambda w, n, a=a: ((np.abs(w[:, 0]-a*.0655) < W/2-.015)*(np.abs(w[:, 1]) < D/2-.015)*(n[:, 2] > .5)).astype(float), 0, .04, True)
        for y in np.linspace(.055, -.05, 8): x = a*.0655-.04+l.R.uniform(-.004, .004); e = x+l.R.uniform(.045, .085); l.scratch((x, y, .014), (e, y+l.R.uniform(-.004, .004), .011), .0007, .0004, U, .0015, RAW, .8)
    l.rub([(-.12, -.07, .014), (.12, -.07, .014)], .03, .8).add(GRIME, lambda w, n: .5*np.clip(noise(w, 40, 2)*1.6, 0, 1))
    B = Bench(128, l)
    for a in (-1, 1):
        def form(p): q = p.copy(); k = np.clip((np.minimum(W/2-.015-np.abs(p[:, 0]), D/2-.015-np.abs(p[:, 1])))/.0015, 0, 1)*(p[:, 2] > 0); q[:, 2] -= .0028*k; return q
        B.board((W, D, .012), (a*.0655, 0, .009), (1, 0, 0), (0, 1, 0), form=form, segs=60, cross=44, edge=.0022, tone=(.95, .1), dents=8, cracks=0, bow=0, twist=0, strip=2+a)
    for y in (-.045, .045): B.add(Rope(turns((0, y, .009), (.010, 0, 0), (0, 0, .0085), 2, (0, .004, 0), 1.0, 30), .0018, 1282+int(y > 0), .7))
    handle(B.P, [(-.09, -.115, .0042), (.0, -.112, .0042), (.085, -.104, .0042)], .0042, 1284, l, mat='side', tone=(1.3, .3), swell=.0, around=14)
    B.iron([(.085, -.104, .0042), (.105, -.102, .0042)], (0, 1, 0), lambda t: .008*(1-t)+.001, lambda t: .007*(1-t)+.001, segs=10); return B.P
