"""A heap of yellow pears."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Lathe, soft
from goods import heap, handled, round_line, one, turn, spin
WOOD, FOOT, CLAY = 'wood_planks', 0, True
PAINT = ((.46, .33, .070), (.40, .19, .045), .92, .62)
def parts():
    s = AGE['seed']
    L = [(.013, 0), (.030, .006), (.036, .024), (.032, .044), (.022, .061), (.016, .074), (.010, .083), (.004, .085)]
    return heap(851+s, L, .070, .75, None, (.022, .0045), life=handled(851, .03), segs=10)
