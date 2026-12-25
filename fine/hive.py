"""A log hive: a hollow trunk with bark, two split logs below, three boards on top, cords."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, cloven, stick, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
WOOD, FOOT, BARK, CAGE = 'wood_planks', .05, True, .014
H, r, Z = .56, .160, .072
SHAPE = lambda th, t: 1+.045*np.cos(2*th+.9)+.030*np.cos(3*th+2.2)+.012*np.cos(8*th+3*t)+.05*(t-.5)**2-.03*t+.055*np.exp(-((th-.7)/.35)**2-((t-.33)/.09)**2)
def parts():
    R = np.random.default_rng(13); u = lambda a, b: float(R.uniform(a, b)); L = Life(18); P = []; top = Z+H; F = np.array([0, -1., 0]); y = -r*1.0
    holes = [(-.034, Z+.150), (.030, Z+.158), (-.004, Z+.212)]
    for x, z in holes:                                                                                                                                                                     # 1
        L.add(6, lambda w, n, x=x, z=z: np.clip((.0125-np.hypot(w[:, 0]-x, w[:, 2]-z))/.0025, 0, 1)*(w[:, 1] < -.05), .016, .08, True); L.add(POLISH, lambda w, n, x=x, z=z: np.exp(-((np.hypot(w[:, 0]-x, w[:, 2]-z)-.012)/.020)**2)*(w[:, 1] < -.05), .0006); L.add(DARK, lambda w, n, x=x, z=z: .75*np.exp(-(np.hypot(w[:, 0]-x, (w[:, 2]-z+.012)*.7)/.040)**2)*(w[:, 1] < -.05))
    L.runs(top+.002, .24, .9, 34, DARK).runs(top, .13, .7, 60, GRIME)                                                                                                                      # 2
    L.add(DARK, lambda w, n: .9*np.clip(1-np.abs(w[:, 2]-top)/.010, 0, 1)*np.clip(.6+noise(w, 25, 4), 0, 1)*(np.abs(n[:, 2]) < .7)); L.sun((.15, -.3, 1), .95, lambda w, n: w[:, 2] > top-.005)
    for _ in range(12): a = u(-2.6, -.5); L.knock((r*math.cos(a), r*math.sin(a), top-u(.004, .03)), u(.008, .018), u(.002, .006))                                                          # 3
    a = -.72; d = np.array([math.cos(a), math.sin(a), 0]); L.split(d*r+(0, 0, top+.004), d*r+(-.006, -.006, Z+.10), .0034, .016, d)                                                       # 4
    L.ground(.085, .9).add(DARK, lambda w, n: .8*np.clip(1.2-w[:, 2]/.05+.4*noise(w, 14, 5), 0, 1))
    P.append(Part('cyl', (H, r), at((0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 0, Z+H/2)), 1100, wood=WOOD, tone=(.85, .3), life=L, shape=SHAPE, edge=.006, around=48, segs=14, rings=2, dents=8, rough=1.2, bark=lambda th, t: np.clip((.985-t)*60, 0, 1)*np.clip(1.5-3*np.exp(-((th+math.pi/2)/.42)**2-((t-.21)/.15)**2), 0, 1)))
    for i, x in enumerate((-.098, .098)):
        sh, bk = cloven(.062, (0, .012), [(math.pi/2, .0320), (-math.pi/2, .042)]); q = stick((x, -.205, .0415), (x*1.05, .205, .0415), .062, .060, 1110+i, .0, 0, wood=WOOD, tone=(.7, .3), life=L, around=24, segs=8, dents=12, rough=1.1); q.shape = sh; q.bark = bk; P.append(q)
    w = [.128, .140, .118]; g = .004; y0 = -sum(w)/2-g; t = .020
    for i in range(3):                                                                                                                                                                     # 2
        X = .425+u(-.02, .02); c = y0+w[i]/2; y0 += w[i]+g; e = u(-.006, .006)
        def form(p, w=w[i], i=i): o = p.copy(); o[:, 0] += np.sign(p[:, 0])*np.clip(np.abs(p[:, 0])*9-1, 0, 1)*.006*noise(p*[0, 1, .4], 40, i); return o
        P.append(Part('box', (X, w[i], t), (lambda p, f=at((1, 0, e), (0, 1, 0), (0, 0, 1), (u(-.008, .008), c, top+t/2-.0016), u(-.0008, .0008), 0, X), v=w[i]: f(p)+np.stack([p[:, 0]*0, p[:, 0]*0, .0022*(2*p[:, 1]/v)**2], 1)), 1120+i, wood=WOOD, strip=(2, 6, 7)[i], tone=((.85, 1.1, .75)[i], .35), tool='adze', edge=.003, segs=10, cross=4, life=L, form=form, cracks=2, dents=10, splits=[(X/2, u(-.03, .03), X/2-u(.08, .2), .0018, .010), (-X/2, u(-.03, .03), -X/2+u(.08, .24), .0020, .010)]))
    P.append(Part('box', (.385, .048, .019), at((0, 1, 0), (-1, 0, 0), (0, 0, 1), (.045, 0, top+t+.0085), 0, .6, .385), 1130, wood=WOOD, strip=4, tone=(.7, .3), tool='adze', edge=.003, segs=8, life=L, cracks=2, dents=10))
    L.rub([(-.12, -.20, top+t*.7), (.12, -.20, top+t*.7)], .022, .9)
    f = lambda z, o: [(m*math.cos(a), m*math.sin(a), z+.004*math.sin(2*a+z*30)+.0098*a/2/math.pi) for a in np.linspace(0, 4*math.pi, 90) for m in [r*float(SHAPE((a+math.pi) % (2*math.pi)-math.pi, (z-Z)/H))+o]]
    for i, z in enumerate((Z+.070, Z+.445)): c = Rope(f(z, .0060), .0050, 1140+i, .75); c.life = Life(5).add(BLEACH, lambda w, n: .5*np.clip(.5+noise(w, 20, 2), 0, 1)); P.append(c)
    zt = top+t+.0245                                     # the cord over the lid, down to the upper ring
    for i, x in enumerate((-.105,)): 
        h = r*.99*math.sqrt(1-(x/r)**2); s = sum(w)/2+.012; line = [(x, -h-.013, Z+.448), (x, -h-.016, top-.05), (x, -s, top-.004), (x, -s-.001, top+t*.6), (x, -s+.012, top+t+.0055), (x, 0, top+t+.0052), (x, s-.012, top+t+.0055), (x, s+.001, top+t*.6), (x, s, top-.004), (x, h+.016, top-.05), (x, h+.013, Z+.448)]; P.append(Rope(line, .0052, 1150+i, .75)); P[-1].life = c.life
    return P
