"""A heap of pomegranates, each with its little crown."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Lathe, soft
from goods import heap, handled, round_line, one, turn, spin
WOOD, FOOT, CLAY = 'wood_planks', 0, True
PAINT = ((.38, .045, .025), (.52, .20, .070), .93, .62)
def parts():
    s = AGE['seed']
    L = round_line(.043, .080, 0)[:-2]+[(.0150, .083), (.0125, .087), (.0135, .092), (.0165, .098), (.0120, .096), (.004, .090)]
    return heap(831+s, L, .085, .7, lambda p, t, r: .0010*np.cos(6*t)*np.clip(r/.04, 0, 1)*(p[:, 2] < .083)+.0025*np.cos(6*t)*(p[:, 2] > .090), (.004, .0045), life=handled(831, .04), segs=12, up=.0024)
