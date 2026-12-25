"""A shallow tray of coiled straw, sewn with strips of bark: for winnowing and bread."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid
WOOD, FOOT, CAGE = 'wood_planks', 0, .010
RM, C, rr = .245, .0112, .0058
zc = lambda r: .0064+.055*np.clip((r-.13)/(RM-.13), 0, 1)**1.8
def life():
    L = Life(63); r = lambda w: np.hypot(w[:, 0], w[:, 1]); L.add(POLISH, lambda w, n: .8*np.clip((r(w)-RM+.03)/.03, 0, 1)).add(GRIME, lambda w, n: .5*np.clip(noise(w, 8, 3)*1.5, 0, 1)*(n[:, 2] < 0)).add(DARK, lambda w, n: .55*np.clip(noise(w, 9, 5)*1.7-.1, 0, 1)*(r(w) < .15)*(n[:, 2] > 0)); return L.sun((0, 0, 1), .30)          # 1 2 3
def parts():
    l = life(); R = np.random.default_rng(63); f = lambda p: np.stack([p[:, 0]*1.012, p[:, 1]*.988, p[:, 2]+.006*(p[:, 0]/RM)**2*np.clip(np.hypot(p[:, 0], p[:, 1])/RM, 0, 1)], 1); t = 2*rr-.0008; O = soft([(.120, 0)]+[(r+.004, float(zc(r))-rr) for r in np.linspace(.145, RM-.01, 6)]+[(RM+.0032, float(zc(RM))-.001), (RM+.0015, float(zc(RM))+rr*1.2)], 2)
    S = Lathe(O, t, t, 631, (1, .12), l, 'straw', f, segs=(14, 14), around=48, back=1.0); n = int((RM-.004)/C); T = 2*math.pi*n; a = np.linspace(.8, T, int(T*RM*.5/.004)); r = C*a/2/math.pi; base = np.stack([r*np.cos(a), r*np.sin(a), zc(r)], 1); A = []
    for j in range(5): p = 2*math.pi*j/5+a*3.1; q = base+np.stack([np.cos(p)*np.cos(a)*rr*.42, np.cos(p)*np.sin(a)*rr*.42, np.sin(p)*rr*.42], 1); A.append((f(q), rr*.56))
    q = np.linspace(0, 2*math.pi*1.02, 300); K = RM-.0045; e = np.stack([np.cos(q), np.sin(q), 0*q], 1)
    for j in range(6): p = 2*math.pi*j/6+q*13; A.append((f(e*(K+np.cos(p)*rr*.62)[:, None]+np.stack([0*q, 0*q, zc(K)+np.sin(p)*rr*.62], 1)), rr*.60))      # the last coil closes the rim
    B = []; s = 0.0
    while s < 6.27: u = np.linspace(0, 2*math.pi, 18); e = np.array([math.cos(s), math.sin(s), 0]); B.append((f(e*(K-.0015)+np.array([0, 0, zc(K)])+np.outer(np.cos(u), e)*(rr*1.28+.0012)+np.outer(np.sin(u), [0, 0, 1])*(rr*1.24+.0010)+np.outer(np.sin(u/2+.8)*.0030, [-e[1], e[0], 0])), .0021*R.uniform(.8, 1.2))); s += .0095/K*R.uniform(.85, 1.15)
    s = 3.0
    while s < T-6.3:          # each stitch goes round its own coil and through the one below
        rk = C*s/2/math.pi+C*.45; u = np.linspace(0, 2*math.pi, 18); e = np.array([math.cos(s), math.sin(s), 0]); g = np.array([-math.sin(s), math.cos(s), 0]); sl = float((zc(rk+.003)-zc(rk-.003))/.006); v = e+np.array([0, 0, sl]); v /= np.linalg.norm(v); m = np.array([-e[0]*v[2], -e[1]*v[2], math.hypot(v[0], v[1])]); B.append((f(e*rk+np.array([0, 0, zc(rk)])+np.outer(np.cos(u), v)*C*.98+np.outer(np.sin(u), m)*(rr+.0012)+np.outer(np.sin(u/2+.8)*.0030, g)), .0021*R.uniform(.8, 1.2))); s += .0125/rk*R.uniform(.85, 1.15)
    S.over = [Strands(A, 632, (1, .10), l), Strands(B, 633, (.88, .75), l, flat=1.0, around=7), Lathe(soft([(.120, .0050)]+[(r+.002, float(zc(r))-.0010) for r in np.linspace(.145, RM-.004, 7)], 2), .0010, .0062, 634, (1, .5), l, 'straw', f, void=True)]; return [S]
