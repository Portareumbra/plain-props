"""A full sack of rough linen, tied at the neck with cord."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Lathe, soft
from goods import heap, handled, round_line, one, turn, spin
WOOD, FOOT, CLAY = 'wood_planks', 0, True
PAINT = ((.42, .32, .19), (.33, .25, .15), .92, 1.15)
def parts():
    s = AGE['seed']
    l = Life(921).ground(.05, .8).add(DARK, lambda w, n: .5*np.clip(noise(w, 6, 3)*1.6-.2, 0, 1)); a = np.random.default_rng(921+s).uniform(0, 6.3)
    L = [(.150, 0), (.185, .020), (.205, .090), (.210, .190), (.195, .290), (.150, .370), (.085, .415), (.046, .435), (.040, .450), (.050, .466), (.074, .492), (.082, .515)]
    def folds(p, n):
        t = np.arctan2(p[:, 1], p[:, 0]); z = p[:, 2]; k = np.exp(-((z-.445)/.075)**2); return .0100*k*np.cos(13*t+2.5*noise(p, 5, 7))+.0075*noise(p, 9, 921)*(z < .42)+.0030*noise(p*[1, 1, .35], 30, 922)+.00045*np.sign(np.sin(z*1100))*np.sign(np.sin(t*230))
    def form(p): q = p.copy(); t = np.arctan2(p[:, 1], p[:, 0]); h = np.clip(p[:, 2]/.45, 0, 1); q[:, :2] *= (1+(.07*np.cos(2*t+a)+.035*np.cos(3*t))*(1-h**3))[:, None]; q[:, 0] += .030*h**2*math.cos(a); q[:, 1] += .030*h**2*math.sin(a); return q
    S = Lathe(soft(L, 3), .004, .430, 921, (1.0, .7), l, form=form, ridges=0., segs=(30, 5), around=48, back=.6, detail=folds)
    c = (.030*math.cos(a), .030*math.sin(a), .447); return [S, Rope(turns(c, (.046, 0, 0), (0, .046, 0), 3, (0, 0, .0075), 1.0, 26), .0042, 922, .9)]
