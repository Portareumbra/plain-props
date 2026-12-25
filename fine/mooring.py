"""A mooring post: a round log with a weathered head and the turns of a rope."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
WOOD, FOOT = 'wood_planks', .10
def parts():
    R = np.random.default_rng(41); u = lambda a, b: float(R.uniform(a, b)); H, r = .92, .095; U = (0, 0, 1)
    L = Life(41); ang = lambda p, a: np.abs((np.arctan2(p[:, 1], p[:, 0])-a+math.pi) % (2*math.pi)-math.pi)
    L.add(POLISH, lambda p, n: .85*np.exp(-((p[:, 2]-.66)/.09)**2)); L.add(WEAR, lambda p, n: .8*np.exp(-((p[:, 2]-.66)/.07)**2)*np.clip(.5+noise(p, (20, 20, 90), 2), 0, 1), .002)
    L.add(BLEACH, lambda p, n: np.clip((p[:, 2]-H+.06)/.03, 0, 1)); L.ground(.22, 1.0); L.add(DARK, lambda p, n: .8*np.clip(1-p[:, 2]/.2+.4*noise(p, 18, 3), 0, 1))
    for a in (.3, 2.2, 4.0): L.split((r*math.cos(a)*1.02, r*math.sin(a)*1.02, H), (r*math.cos(a), r*math.sin(a), H-u(.18, .4)), u(.0024, .004), .016, (math.cos(a), math.sin(a), 0))
    for a, l in ((.9, .8), (3.1, .65), (5.2, .9)): L.split((0, 0, H), (r*math.cos(a)*l, r*math.sin(a)*l, H), .0022, .012, U)
    for _ in range(34): a, z = u(0, 6.3), u(.1, H); L.knock((r*math.cos(a), r*math.sin(a), z), u(.008, .025), u(.002, .007))
    def head(p): o = p.copy(); e = np.hypot(p[:, 1], p[:, 2])/r; o[:, 0] -= .028*np.clip(e, 0, 1)**3*np.clip((p[:, 0]-H/2+.05)/.05, 0, 1); return o
    P = [Part('cyl', (H, r), at((0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 0, H/2)), 4100, wood=WOOD, tone=(.78, .4), life=L, form=head, edge=.014, around=40, segs=20, rings=3, dents=40, rough=1.2, tool='adze',
             shape=lambda th, t: 1+.022*np.cos(2*th+.6)+.016*np.cos(5*th+2*t)-.05*np.exp(-((t-.72)/.07)**2))]
    q = r*.957+.0105
    P.append(Rope([np.array(v) for v in turns((0, 0, .625), (q, 0, 0), (0, q, 0), 5, (0, 0, .0205), sq=1)], .0105, 4110, 1.0)); P[-1].life = Life(42).rub([(q, 0, .66), (-q, 0, .66)], .03, .8)
    tail = [(q, 0, .7275), (q+.004, .03, .70), (q+.012, .05, .52), (q+.008, .055, .34), (q+.010, .06, .22)]
    P.append(Rope(tail, .0105, 4111, .9)); P[-1].life = Life(43).ground(.3, .8)
    return P
