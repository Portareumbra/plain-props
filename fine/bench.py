"""A bench: one split plank on four legs that come through it, three rungs."""
import math, numpy as np
from fine import Part, Life, at, nail, noise, stick, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
WOOD, FOOT = 'wood_planks', .045
X, Y, H, T = 1.22, .285, .435, .052
SIT = (-.31, .27)
low = lambda x, y: sum(.0085*np.exp(-((x-c)/.17)**2-((y+.01)/.12)**2) for c in SIT)
def life():
    L = Life(12); R = L.R; U = (0, 0, 1); F = (0, -1, 0); top = lambda w, n: (w[:, 2] > H-.022)*np.clip(n[:, 2]*2, 0, 1)
    for c in SIT: L.add(POLISH, lambda w, n, c=c: .95*np.exp(-((w[:, 0]-c)/.17)**2-((w[:, 1]+.02)/.13)**4)*top(w, n), .0004)                                              # 1
    L.add(BLEACH, lambda w, n: .8*np.clip(1-sum(np.exp(-((w[:, 0]-c)/.19)**2) for c in SIT)+.4*noise(w*[.2, 1, 1], 40, 2), 0, 1)*top(w, n)); L.sun((0, -1, .5), .8, lambda w, n: w[:, 2] > H-T-.01)
    for c in SIT: L.add(WEAR, lambda w, n, c=c: .8*np.exp(-((w[:, 0]-c)/.16)**2)*np.clip(1-np.abs(w[:, 1]+Y/2-.004)/.014, 0, 1)*(w[:, 2] > H-.03)*np.clip(.6+noise(w, 20, 3), 0, 1), .0012)         # 2
    for x, y, r in ((.505, .035, .043), (.47, -.055, .036)): L.ring((x, y, H), r, U, .6)                                                                                    # 4
    L.spill([(.54, .02, H), (.57, -.05, H), (.565, -.15, H-.02), (.565, -.15, H-T)], .007, .45)
    L.drag((-.53, -.03, H), (.25, 1, 0), (.045, 0, 0), U, 12, .10, (.0008, .0014), (.0008, .0018), .10); L.drag((-.02, 0, H), (1, .1, 0), (0, .1, 0), U, 26, .22, (.0006, .0010), (.0001, .0004), .5)        # 5
    for _ in range(22): L.knock((R.uniform(-X/2, X/2), R.choice([-1, 1])*Y/2, H-R.uniform(.002, .045)), R.uniform(.006, .016), R.uniform(.001, .004))
    L.ground(.06, .9).add(WEAR, lambda w, n: np.clip(1-w[:, 2]/.012, 0, 1)*np.clip(.3+1.5*noise(w, 60, 7), 0, 1), .0025); return L
def parts():
    l = life(); P = []
    def form(p):
        q = p.copy(); k = np.clip(p[:, 2]/T*2, 0, 1); q[:, 2] -= low(p[:, 0], p[:, 1])*k; f = np.clip(-p[:, 1]/Y*2, 0, 1); x = np.stack([p[:, 0], p[:, 0]*0, p[:, 0]*0], 1)
        q[:, 1] += f*(.013*noise(x, 3.1, 7)+.006*noise(x, 9, 8)-.012*np.clip(-p[:, 2]/T*2, -1, 1)*.6); q[:, 1] += np.clip(p[:, 1]/Y*2, 0, 1)*.005*noise(x, 4, 9); q[:, 0] += .006*noise(p*[0, 1, .3], 22, 5)*np.clip(np.abs(p[:, 0])/X*8-3, 0, 1); return q
    P.append(Part('box', (X, Y, T), at((1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, H-T/2), 0, .8, X), 700, wood=WOOD, strip=5, tone=(.86, .25), edge=.006, segs=34, cross=8, tool='adze', cracks=2, dents=26, form=form, life=l, splits=[(X/2, .048, X/2-.33, .0024, .014), (X/2, -.071, X/2-.12, .0014, .008), (-X/2, .015, -X/2+.21, .0019, .011)]))
    feet = []
    for i, (a, b) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        t = np.array([a*(X/2-.165), b*(Y/2-.072), 0]); t[2] = H-low(t[0], t[1])+.0060; f = np.array([a*(X/2-.105), b*(Y/2-.012), 0]); feet.append((f, t)); s = stick(f, t, .0225, .0185, 710+i, .007, 2, wood=WOOD, tone=(1.28, .25) if i == 1 else ((.66, .72, .6, .75)[i], .3), tool='knife', life=l, edge=.004, around=16)
        P.append(s); s.warp = lambda p, g=s.warp: (lambda q: np.stack([q[:, 0], q[:, 1], np.clip(q[:, 2], 0, H-low(q[:, 0], q[:, 1])+.0042)], 1))(g(p))
    g = lambda i, h: feet[i][0]+(feet[i][1]-feet[i][0])*h
    def tread(p): q = p.copy(); q[:, 2] = np.minimum(p[:, 2], .013-.0055*np.exp(-(p[:, 0]/.30)**4)); return q
    P.append(stick(g(0, .33), g(1, .34), .0145, .0135, 720, .006, 3, wood=WOOD, tone=(.8, .3), tool='knife', life=l, form=tread)); l.rub([g(0, .33)+(.12, 0, .012), g(1, .34)+(-.12, 0, .012)], .013, 1.0, .0005)           # 6
    P.append(stick(g(1, .45), g(2, .45), .0125, .0125, 721, .002, 1, wood=WOOD, tone=(.7, .3), tool='knife', life=l)); P.append(stick(g(3, .45), g(0, .45), .0125, .0125, 722, .002, 1, wood=WOOD, tone=(.75, .3), tool='knife', life=l)); return P
