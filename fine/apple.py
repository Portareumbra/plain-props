"""A heap of small red and yellow apples."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Lathe, soft
from goods import heap, handled, round_line, one, turn, spin
WOOD, FOOT, CLAY = 'wood_planks', 0, True
PAINT = ((.42, .030, .018), (.55, .34, .07), .93, .50)
def parts():
    s = AGE['seed']
    return heap(821+s, round_line(.034, .060, .011), .067, .6, lambda p, t, r: .0008*np.cos(5*t)*np.clip(r/.03, 0, 1), (.018, .0045), life=handled(821, .03))
