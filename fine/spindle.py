"""A drop spindle: a smooth stick, a clay whorl and the spun thread wound above it."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CLAY, CAGE = 'wood_planks', 0, True, .006
rad = lambda z: np.interp(z, [.066, .075, .10, .135, .160], [.0075, .019, .022, .015, .0060])
def parts():
    l = Life(106); l.rub([(0, 0, .19), (0, 0, .25)], .03, 1.0).add(DARK, lambda w, n: .4*np.clip(noise(w, 90, 2)*1.6, 0, 1))
    B = Bench(106, l); P = [B.pole((0, 0, 0), (0, 0, .265), .0052, .0042, .0004, 0, around=18, segs=34, tone=(.85, .08), edge=.0015)]
    P.append(Lathe(soft([(.0075, .034), (.020, .038), (.027, .048), (.022, .060), (.0080, .064)], 3), .006, .040, 1061, (.75, .35), l, segs=(18, 4), around=44, ridges=.0003, pitch=.005, bands=((.047, .051),), chips=((1.0, 'rim', .004),)))
    T = []
    for i in range(1600): f = i/1600; a = f*2*math.pi*40; z = .070+.086*(.5-.5*math.cos(f*math.pi*3)); r = float(rad(z))*(.90+.12*f); T.append((r*math.cos(a), r*math.sin(a), z))
    S = Lathe([(float(rad(z))*.96, float(z)) for z in (.066, .072, .085, .10, .12, .14, .16)], .004, .070, 1062, (1.0, .05), l, 'straw', segs=(14, 4), around=36); S.over = [Strands([(np.array(T), .0014)]+[(np.array([(float(rad(z))*.9*math.cos(a), float(rad(z))*.9*math.sin(a), z) for z in np.linspace(.067, .159, 14)]), .0022) for a in np.linspace(0, 6.283, 36)], 1063, (1.0, .05), l, around=6)]; P.append(S)
    P.append(Rope(np.array(soft([T[-1], (.004, .006, .20), (.0055, 0, .245), (0, .0055, .258), (-.0055, 0, .262), (0, -.0055, .266), (.0045, 0, .268)], 3)), .0010, 1064, 1.2)); return P
