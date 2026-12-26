"""A fish trap of willow rods, stood on its wide end to dry: open work one can see through, with its funnel and a carrying cord."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import handle
WOOD, FOOT, CAGE = 'wood_planks', 0, .003
H, NS = .62, 22
rad = lambda h, a: np.interp(h, [0, .05, .16, .32, .46, .55, .62], [.170, .180, .185, .155, .105, .060, .040])*(1+.012*np.cos(2*a))
def parts():
    l = Life(121); l.add(DARK, lambda w, n: .8*np.clip(noise(w, 7, 2)*1.4+.3*(1-w[:, 2]/.3), 0, 1)).add(GRIME, lambda w, n: .7*np.clip(1-w[:, 2]/.07+.7*noise(w, 18, 4), 0, 1)).sun((.3, -.7, .6), .6).rub([(.04, 0, .60), (-.04, 0, .60)], .05, .9)
    R = np.random.default_rng(121); P = []; k = 0
    def rod(C, r, tone): nonlocal k; k += 1; handle(P, C, r, 12100+k, l, mat='straw', swell=0, around=7, tone=(tone, .9), rough=0)
    for i in range(NS):
        a = 2*math.pi*i/NS; h = np.linspace(.0047, H, 16); b = a+R.uniform(-.03, .03)+.10*(h/H-.5)*R.uniform(-.3, 1.0)
        rod(np.stack([rad(h, b)*np.cos(b), rad(h, b)*np.sin(b), h], 1), .0046, R.uniform(.45, .65))
    for j, z in enumerate((.0086, .058, .102, .148, .196, .244, .292, .340, .388, .436, .486, .540, .590)):
        a = np.linspace(0, 2*math.pi*1.03, 40)+R.uniform(0, 6.3); edge = j in (0, 12); r = rad(z, a)+(.0062 if j % 2 else -.0060)+np.clip((a-a[0]-5.5)/.7, 0, 1)*(.013 if edge else .0062)      # the lapped end rides outside its own beginning, never in the same place
        rod(np.stack([r*np.cos(a), r*np.sin(a), z+R.uniform(-.006, .006)*(not edge)+.004*np.sin(a*3+j)*(not edge)], 1), .0085 if edge else .0040, R.uniform(.35, .6))
    for i in range(14):
        b = 2*math.pi*i/14; z = np.linspace(.008, .17, 10); r = rad(0, b)*(1-z/.17*.66)-.010
        rod(np.stack([r*math.cos(b), r*math.sin(b), z], 1), .0034, R.uniform(.4, .6))
    a = np.linspace(0, 2*math.pi*1.03, 30); r = .053+np.clip((a-5.5)/.7, 0, 1)*.0058; rod(np.stack([r*np.cos(a), r*np.sin(a), a*0+.172], 1), .0038, .45)
    t = np.linspace(0, math.pi, 30); P.append(Rope(np.stack([.042*np.cos(t), t*0, H-.004+.075*np.sin(t)], 1), .0065, 1215, .8)); return P
