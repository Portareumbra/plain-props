"""Four ribbed melons, one on top."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Lathe, soft
from goods import heap, handled, round_line, one, turn, spin
WOOD, FOOT, CLAY = 'wood_planks', 0, True
PAINT = ((.27, .30, .085), (.50, .43, .19), .90, .80)
def parts():
    s = AGE['seed']
    return heap(901+s, round_line(.095, .165, .012, .3), .190, .7, lambda p, t, r: .0060*(np.abs(np.cos(5*t))-.5)*np.clip(r/.06, 0, 1)+.0012*noise(p, 70, 901), (.025, .0075), rings=(.62, .1, 0) if 0 else (1.05, .6, 0), life=handled(901, .08), segs=16, around=30)
