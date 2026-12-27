"""A heap of dark figs."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Lathe, soft
from goods import heap, handled, round_line, one, turn, spin
WOOD, FOOT, CLAY = 'wood_planks', 0, True
PAINT = ((.060, .022, .050), (.135, .080, .050), .93, .75)
def parts():
    s = AGE['seed']
    L = [(.008, 0), (.020, .004), (.026, .017), (.024, .030), (.015, .042), (.008, .050), (.0055, .056), (.004, .060)]
    return heap(841+s, L, .050, .7, lambda p, t, r: .0006*np.cos(16*t)*np.clip(r/.02, 0, 1), (.008, .0045), life=handled(841, .02))
