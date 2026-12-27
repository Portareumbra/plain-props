"""A heap of white garlic heads."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Lathe, soft
from goods import heap, handled, round_line, one, turn, spin
WOOD, FOOT, CLAY = 'wood_planks', 0, True
PAINT = ((.62, .56, .47), (.52, .38, .36), .88, .95)
def parts():
    s = AGE['seed']
    L = [(.009, 0), (.024, .004), (.029, .015), (.025, .027), (.013, .037), (.007, .044), (.0055, .052), (.004, .058)]
    return heap(871+s, L, .055, .5, lambda p, t, r: -.0036*np.exp(-(((t*9/2/math.pi) % 1-.5)/.10)**2)*np.clip(r/.02, 0, 1)*np.clip(1-p[:, 2]/.040, 0, 1), (.018, .0045), life=handled(871, .02), around=20)
