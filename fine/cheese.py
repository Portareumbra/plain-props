"""Five round cheeses in two leaning piles, the rind rubbed with oil."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Lathe, soft
from goods import heap, handled, round_line, one, turn, spin
WOOD, FOOT, CLAY = 'wood_planks', 0, True
PAINT = ((.56, .36, .13), (.66, .50, .26), .90, .62)
def parts():
    s = AGE['seed']
    P = []; R = np.random.default_rng(911+s)
    for i, (x, y, n) in enumerate(((0, 0, 3), (.235, .05, 2))):
        for k in range(n):
            r = .105-.006*k+R.normal(0, .003); L = [(r*.90, 0), (r, .010), (r*1.02, .030), (r, .050), (r*.90, .060), (r*.4, .0605), (.004, .060)]; j = R.normal(0, .010, 2)
            P += one(L, (x+j[0], y+j[1], .030+.0600*k), spin(R.uniform(-.8, .8)), 9110+50*i+3*k, (float(R.uniform(.85, 1.1)), .8), lambda p, t, r: -.0014*np.clip(np.cos(t*46+p[:, 2]*140), 0, 1)*(np.abs(p[:, 2]-.030) < .022)*(r > .08)-.0006*np.clip(noise(p, 90, 9), 0, 1), (.004, .0045), None, 8, 36, handled(911+k, .02))
    return P
