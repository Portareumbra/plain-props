"""A heap of brown onions with dry necks."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Lathe, soft
from goods import heap, handled, round_line, one, turn, spin
WOOD, FOOT, CLAY = 'wood_planks', 0, True
PAINT = ((.40, .130, .030), (.62, .33, .10), .92, .55)
def parts():
    s = AGE['seed']
    L = [(.010, 0), (.028, .006), (.0375, .022), (.0370, .036), (.0290, .050), (.0130, .058), (.0060, .063), (.0035, .068)]
    return heap(811+s, L, .070, .55, lambda p, t, r: .00015*np.cos(26*t)*np.clip(r/.03, 0, 1)-.0008*np.exp(-((t-1)/.05)**2), (.016, .0036), life=handled(811, .03), up=.0024)
