"""A mooring post of one weathered trunk, worn by ropes, a few turns still on it."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CAGE = 'wood_planks', .18, .012
H, r = .86, .115
def parts():
    l = Life(123); l.sun((.4, -.6, .8), .9).ground(.14, 1.0).add(DARK, lambda w, n: .85*np.clip(1-w[:, 2]/(.20+.05*noise(w*[1, 1, 0], 18, 2)), 0, 1)).add(BLEACH, lambda w, n: .8*np.exp(-((w[:, 2]-.23)/.018)**2)*np.clip(noise(w, 30, 3)*1.8+.4, 0, 1))
    for z in (.50, .56, .63):
        t = np.linspace(0, 6.3, 25); l.rub([tuple(q) for q in np.stack([r*np.cos(t), r*np.sin(t), z+.008*np.sin(t*2+z*9)], 1)], .012, .9, .0025)
    for a in (.3, 1.9, 3.5, 5.0): d = np.array([math.cos(a), math.sin(a), 0]); l.split(d*r+(0, 0, H), d*r*.96+(0, 0, H-l.R.uniform(.14, .42)), .0035, .018, d); l.split(d*r*.9+(0, 0, H), d*.02+(0, 0, H), .0030, .016, (0, 0, 1))
    for _ in range(30): a = l.R.uniform(0, 6.3); l.knock((r*math.cos(a), r*math.sin(a), l.R.uniform(.2, H)), l.R.uniform(.008, .02), l.R.uniform(.002, .006))
    B = Bench(123, l); B.add(up(r, H, 0, 1231, l, wood='wood_planks', tone=(.75, .45), around=56, segs=20, rings=7, edge=.022, dents=40, rough=1.8, cracks=4, shape=lambda th, t: (1+.035*np.cos(2*th+.5)+.03*np.cos(3*th+2+t*3)+.012*np.cos(9*th+t*5))*(1-.07*np.exp(-((t-.65)/.12)**2))*(1+.08*np.clip(1-t*5, 0, 1))))
    B.hoop((0, 0, H-.085), (0, 0, 1), r*1.008, .045, .006, segs=64, over=.04, start=1.0)
    z = .25
    for j in range(5): rr = r*1.05+.011; B.add(Rope(turns((0, 0, z+.072), (rr*.98, 0, 0), (0, rr*.98, 0), 1, (0, 0, .024), 1.0, 60), .0125, 1233+j, .8)); z += .024
    B.add(Rope(np.array(soft([(rr*.98, 0, .43), (rr*1.12, .03, .34), (rr*1.18, .07, .18), (rr*1.25, .09, .05), (rr*1.6, .11, .014), (rr*2.4, .06, .0128), (rr*3.0, -.04, .0128)], 3)), .0125, 1240, .8)); return B.P
