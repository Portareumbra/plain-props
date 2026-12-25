"""A tall carrying basket for the back, with two rope straps."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid
WOOD, FOOT, CAGE = 'wood_planks', 0, .012
H, NS = .52, 26
ob = lambda a: 1+.10*np.cos(2*a)+.012*np.cos(3*a+1)
rad = lambda h, a: (.115+.085*np.clip(h/H, 0, 1)**.85)*ob(a)
def life():
    L = Life(62); L.add(POLISH, lambda w, n: .9*np.exp(-((w[:, 2]-.27)/.14)**2)*np.clip(w[:, 1]*9-.4, 0, 1)).add(GRIME, lambda w, n: .85*np.clip(1-w[:, 2]/.06+.7*noise(w, 12, 4), 0, 1)).add(DARK, lambda w, n: .5*np.clip(1-w[:, 2]/.12+.6*noise(w, 9, 3), 0, 1)); return L.sun((.2, -.8, .8), .7)          # 1 2 3
def parts():
    l = life(); R = np.random.default_rng(62); rr, amp = .0040, .0050; w = amp+rr+.0006; q0 = lambda h: float(rad(h, math.pi/4-.02))
    O = soft([(q0(0)-.004, 0), (q0(0)+w, .005)]+[(q0(h)+w, h) for h in np.linspace(.03, H-.016, 9)]+[(q0(H)+w+.004, H-.004), (q0(H)+w+.001, H+.009)], 2); f = lambda p: p*np.stack([ob(np.arctan2(p[:, 1], p[:, 0]))]*2+[np.ones(len(p))], 1)
    S = Lathe(O, 2*w-.001, .020, 621, (.95, .9), l, 'straw', f, segs=(24, 10), around=44, back=.55); V = Lathe([(r-w-.0002, z) for r, z in O], .0010, .0095, 622, (1, .9), l, 'straw', f, void=True); hs = np.arange(.012, H-.004, 2*rr*.94); A = weave(rad, hs, NS, rr, amp, R, .0011, .016)
    A += [(np.stack([rad(h, a)*np.cos(a), rad(h, a)*np.sin(a), h], 1), .0048) for a in (2*math.pi*np.arange(NS)/NS) for h in [np.linspace(.004, H, 80)]]; a = np.linspace(0, 2*math.pi, 520); A += braid(np.stack([(rad(H, a)+.001)*np.cos(a), (rad(H, a)+.001)*np.sin(a), H+.0015+a*0], 1), .0108, 1)
    for i in range(8): b = math.pi*i/8; t = np.linspace(-.11, .11, 30); A.append((np.stack([t*math.cos(b)*1.08, t*math.sin(b)*.92, t*0+.015], 1), .0040))
    for k, r0 in enumerate(np.arange(.012, .112, .0075)): b = np.linspace(0, 6.4, 40+int(r0*2000)); A.append((np.stack([r0*1.08*np.cos(b), r0*.92*np.sin(b), .015+.0036*np.cos(8*b+(k % 2)*math.pi)], 1), .0038))
    S.over = [Strands(A, 623, (.95, .9), l), V]; P = [S]
    for s in (-1, 1):
        y = lambda h: float(rad(h, math.pi/2-.5)*math.sin(math.pi/2-.5))+.009; x = s*.080; C = soft([(x, y(.43)-.03, .43), (x, y(.43)+.010, .435), (x*1.12, y(.43)+.055, .40), (x*1.25, y(.25)+.075, .25), (x*1.15, y(.10)+.045, .12), (x, y(.10)+.006, .085), (x, y(.10)-.03, .09)], 4); r = Rope(C, .0075, 630+s, .95); r.life = Life(4).rub([(x, y(.43)+.05, .40), (x*1.2, y(.3)+.07, .28)], .06, .9); P.append(r)
    return P
