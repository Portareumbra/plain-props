"""A feeding trough of five thick boards on two sleepers, pegged."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT = 'weathered_brown_planks', .07
X = 1.20
def parts():
    l = Life(120); U = (0, 0, 1); l.ground(.11, .9).add(DARK, lambda w, n: .75*np.clip((.17-w[:, 2])/.03+.5*noise(w, 8, 2), 0, 1)*(np.abs(w[:, 1]) < .14)*(np.abs(w[:, 0]) < X/2-.02)*(w[:, 2] > .085))
    l.add(WEAR, lambda w, n: np.clip((w[:, 2]-.275)/.02, 0, 1)*np.clip(.5+1.5*noise(w, 14, 3), 0, 1), .006).add(POLISH, lambda w, n: .8*np.clip((w[:, 2]-.25)/.04, 0, 1)*np.exp(-(w[:, 0]/.35)**2)).sun((0, -1, .6), .6).runs(.29, .16, .6, 50)
    B = Bench(120, l, WOOD, (.72, .95), (.15, .35)); u = B.u
    B.board((X-.05, .22, .032), (0, 0, .086), (1, 0, 0), (0, 1, 0), segs=20, cross=5, dents=14)
    for a in (-1, 1):
        y = np.array((0, a*math.sin(.33), math.cos(.33))); B.board((X, .215, .032), (0, a*(.125+.033), .178), (1, 0, 0), y, segs=30, cross=6, dents=18, splits=[(-X/2*a, u(-.04, .04), -X/2*a+a*u(.15, .3), .002, .012)])
        B.board((.335, .20, .034), (a*(X/2-.05), 0, .178), (0, 1, 0), (0, 0, 1), segs=10, cross=5, form=lambda p: p*np.stack([1+.20*np.clip(p[:, 1]/.1, -1, 1)*0+np.clip(p[:, 1]/.1+1, 0, 2)*.12-.12, p[:, 0]*0+1, p[:, 0]*0+1], 1))
        B.board((.44, .085, .070), (a*(X/2-.17), 0, .035), (0, 1, 0), (1, 0, 0), segs=12, edge=.008)
        for b in (-1, 1):
            for z in (.11, .235): B.peg((a*(X/2-.05), b*(.133+(z-.09)*.36+.018), z), (0, b, -.3*1), .0085)
    for q in B.P[:1]: pass
    return B.P
