"""A round flat loaf, scored into eight parts before baking."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT, CLAY, CAGE = 'wood_planks', 0, True, .012
def parts():
    l = Life(113); r = lambda w: np.hypot(w[:, 0], w[:, 1]); l.add(DARK, lambda w, n: .75*np.clip(noise(w, 16, 2)*1.4+(w[:, 2]-.050)*22, 0, 1), 0, .5).add(BLEACH, lambda w, n: .7*np.clip(noise(w, 28, 3)*1.8-.2, 0, 1)*(w[:, 2] > .02)).add(DARK, lambda w, n: .8*np.clip(1-w[:, 2]/.010, 0, 1))
    def cut(p, n):
        a = np.arctan2(p[:, 1], p[:, 0])+.04*noise(p, 30, 4); d = np.abs(((a+math.pi/8) % (math.pi/4))-math.pi/8)*np.hypot(p[:, 0], p[:, 1]); top = np.clip((p[:, 2]-.030)/.012, 0, 1); return -.0085*np.exp(-(d/.0045)**2)*top+.0022*noise(p, 55, 5)+.0009*noise(p, 190, 6)
    def form(p): q = p.copy(); a = np.arctan2(p[:, 1], p[:, 0]); q[:, :2] *= (1+.03*np.cos(2*a+1)+.018*np.cos(3*a))[:, None]; d = np.abs(((a+math.pi/8) % (math.pi/4))-math.pi/8)*np.hypot(p[:, 0], p[:, 1]); q[:, 2] -= .0050*np.exp(-(d/.012)**2)*np.clip((p[:, 2]-.030)/.012, 0, 1); return q
    O = soft([(.085, 0), (.110, .008), (.120, .024), (.112, .040), (.085, .052), (.045, .058), (.004, .060)], 3)
    S = Lathe(O, .012, .006, 1131, (1.0, .85), l, form=form, segs=(34, 3), around=96, ridges=.0, detail=cut); return [S, Part('cyl', (.008, .0085), at((0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 0, .0435)), 1132, mat='clay', life=l, edge=.003, around=24, tone=(1.0, .85), cracks=0)]
