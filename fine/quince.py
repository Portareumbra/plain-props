"""A heap of knobbly yellow quinces."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Lathe, soft
from goods import heap, handled, round_line, one, turn, spin
WOOD, FOOT, CLAY = 'wood_planks', 0, True
PAINT = ((.58, .39, .055), (.42, .30, .070), .92, .80)
def parts():
    s = AGE['seed']
    return heap(861+s, round_line(.042, .080, .008), .084, .7, lambda p, t, r: .0035*noise(p, 34, 861)+.0018*np.cos(5*t)*np.clip(p[:, 2]/.08, 0, 1), (.012, .0048), life=handled(861, .04))
