"""A storage jar with two small handles: thrown in parts, thick rim, a painted band."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, nail, noise, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, soft
WOOD, FOOT, CLAY = 'wood_planks', .07, True
H, R = .74, .255
def life():
    L = Life(51); rad = lambda w: np.hypot(w[:, 0], w[:, 1])
    L.runs(H-.01, .34, .8, 26, DARK, lambda w, n: np.exp(-((np.arctan2(w[:, 1], w[:, 0])+1.2)/.55)**2)*(n[:, 2] > -.6)).add(POLISH, lambda w, n: .8*np.clip(1-np.abs(w[:, 2]-H)/.03, 0, 1)*np.clip(.5+noise(w, 9, 2), 0, 1))                    # 1
    L.add(BLEACH, lambda w, n: .85*np.exp(-((w[:, 2]-.16+.05*noise(w, 6, 3))/.045)**2)*np.clip(noise(w, 22, 4)*1.8+.35, 0, 1)*(rad(w) > R*.55)).ground(.10, .95)                                                                               # 2
    for a in (-1, 1): L.rub([(a*(R+.03), -.03, .56), (a*(R+.03), .03, .56)], .045, .9)
    rg = L.R
    for _ in range(14): t = rg.uniform(-2.9, .4); z = rg.uniform(.22, .52); d = rg.normal(0, .15); r = R*1.02; L.scratch((r*math.cos(t), r*math.sin(t), z), (r*math.cos(t+d), r*math.sin(t+d), z+rg.uniform(-.05, .05)), .0008, .0003, (math.cos(t), math.sin(t), 0), 0, RAW, .7)            # 3
    return L.add(DARK, lambda w, n: .55*(rad(w) < R*.93)*(n[:, 2] > -.2)*np.clip((.42-w[:, 2])/.05+.5*noise(w, 9, 7), 0, 1)*(w[:, 2] > .02)*(n[:, 0]*w[:, 0]+n[:, 1]*w[:, 1] < 0))
def parts():
    l = life(); B = Bench(51, l); O = soft([(.105, 0), (.112, .004), (.150, .06), (.222, .20), (R*1.02, .36), (.246, .50), (.196, .61), (.150, .665), (.146, .690), (.178, .712), (.182, .728), (.172, H)], 3)
    def form(p): q = p.copy(); t = np.arctan2(p[:, 1], p[:, 0]); k = np.sin(np.clip(p[:, 2]/H, 0, 1)*math.pi); q[:, :2] *= (1+.014*np.cos(2*t+.5)*k+.008*np.cos(3*t+2)*k)[:, None]; q[:, 0] += .012*(p[:, 2]/H)**2; q[:, 2] += .004*np.cos(t-1)*(p[:, 2]/H)**6; return q
    J = B.add(Lathe(O, .013, .018, 511, (.95, .12), l, form=form, segs=(26, 12), around=48, bands=((.545, .566), (.528, .534)), chips=((-.9, 'rim', .020), (-2.0, 'rim', .011), (1.9, 'rim', .015), (-1.4, 'foot', .022), (.6, 'foot', .016), (-2.7, 'foot', .013)), pitch=.016, ridges=.0011))
    for a in (-1, 1): s = Part('cyl', (.17, .0150), None, 520+a, mat='clay', edge=.003, around=12, segs=14, tone=(.95, .12), life=l); F = np.linspace(-1.35, 1.35, 60); C = np.stack([a*(.222-.026*(F+1.35)/2.7*2+.052*np.cos(F)), F*0, .575+.050*np.sin(F)-.026*np.cos(F)], 1)+np.array([a*.004+.008, 0, 0]); s.warp = bar(C, s.size[0], a); B.add(s)
    return B.P
def bar(C, L, a):
    g = np.linspace(0, 1, len(C)); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); S = np.array([0, 1., 0]); N = np.cross(T, S); f = lambda A, x: np.stack([np.interp(x, g, A[:, i]) for i in range(3)], 1)
    def warp(p): x = np.clip(p[:, 0]/L+.5, 0, 1); k = 1+.35*(2*np.abs(x-.5))**6; return f(C, x)+p[:, 1:2]*S*k[:, None]*1.25+f(N, x)*(p[:, 2]*k*.85)[:, None]
    return warp
