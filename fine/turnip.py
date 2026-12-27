"""A heap of white turnips with violet shoulders."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Lathe, soft
from goods import heap, handled, round_line, one, turn, spin
WOOD, FOOT, CLAY = 'wood_planks', 0, True
PAINT = ((.60, .52, .42), (.28, .060, .150), .90, .75)
def parts():
    s = AGE['seed']
    L = [(.006, 0), (.012, .012), (.030, .024), (.040, .040), (.037, .054), (.022, .062), (.010, .064), (.004, .064)]
    return heap(881+s, L, .074, .7, lambda p, t, r: -.0009*np.clip(noise(p*[1, 1, 6], 26, 881), 0, 1), (.012, .0060), life=handled(881, .03), lay=.70)
