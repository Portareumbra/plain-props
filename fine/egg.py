"""A heap of hens' eggs."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Lathe, soft
from goods import heap, handled, round_line, one, turn, spin
WOOD, FOOT, CLAY = 'wood_planks', 0, True
PAINT = ((.62, .43, .29), (.70, .60, .48), .93, .85)
def parts():
    s = AGE['seed']
    L = [(.007, 0), (.017, .004), (.0215, .016), (.0205, .030), (.0135, .044), (.0075, .049), (.004, .050)]
    return heap(891+s, L, .044, .8, None, 0, life=handled(891, .01), rings=(2.05, 1.6, .7), around=14)
