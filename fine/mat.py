"""A plaited rush mat with sewn borders, one corner lifted."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid
WOOD, FOOT, CAGE = 'wood_planks', 0, .008
X, Y, P0 = 1.30, .72, .0105
def lie(p): q = p.copy(); u, v = p[:, 0]/X, p[:, 1]/Y; q[:, 2] += .0022*(1+noise(np.stack([p[:, 0], p[:, 1], p[:, 0]*0], 1), 3.2, 4))+.045*np.clip(u+v*.8-.72, 0, 1)**2*9; q[:, 1] += .006*np.sin(p[:, 0]*3.1+1); q[:, 0] += .005*np.sin(p[:, 1]*5); return q
def life():
    L = Life(64); L.add(POLISH, lambda w, n: .7*np.exp(-((w[:, 0]+.1)/.34)**2-(w[:, 1]/.2)**2)*np.clip(.6+noise(w, 6, 2), 0, 1)).add(GRIME, lambda w, n: .75*np.clip(noise(w, 5, 3)*1.7-.05, 0, 1)).add(BLEACH, lambda w, n: .6*np.clip(w[:, 0]*1.8-.2+.5*noise(w, 4, 5), 0, 1)); L.ring((.38, -.12, .004), .055, (0, 0, 1), .7); return L          # 1 2 3
def parts():
    l = life(); R = np.random.default_rng(64); T = .0052; S = Part('box', (X, Y, T), lambda p: lie(p+np.array([0, 0, T/2])), 640, mat='straw', edge=.0016, segs=26, cross=14, tone=(1, .15), life=l, back=.35, cracks=0, dents=0, wander=0); A = []; W = []; a = .0011
    nx, ny = int((X-.03)/P0), int((Y-.03)/P0); xs = (np.arange(nx)-(nx-1)/2)*P0; ys = (np.arange(ny)-(ny-1)/2)*P0
    for j, y in enumerate(ys): x = np.linspace(-X/2+.008, X/2-.008, int(X/.0035)); i = (x-xs[0])/P0; A.append((lie(np.stack([x, y+.0007*noise(np.stack([x, x*0+j, x*0], 1), 9, 3), .0030+a*np.clip(1.6*np.sin(math.pi*(i+j+.5)/2), -1, 1)], 1)), P0*.47*R.uniform(.88, 1.02)))          # over two, under two
    for i, x in enumerate(xs): y = np.linspace(-Y/2+.008, Y/2-.008, int(Y/.0035)); j = (y-ys[0])/P0; W.append((lie(np.stack([x+.0007*noise(np.stack([y, y*0+i, y*0], 1), 9, 5), y, .0030-a*np.clip(1.6*np.sin(math.pi*(i+j+.5)/2), -1, 1)], 1)), P0*.47*R.uniform(.88, 1.02)))
    f = np.linspace(-1, 1, 420); g = np.linspace(-1, 1, 240); E = []
    for s in (-1, 1): E += [(lie(q), r) for q, r in braid(np.stack([f*(X/2-.004), f*0+s*(Y/2-.006), f*0+.0044], 1), .0052, 5, 3, 7)]+[(lie(q), r) for q, r in braid(np.stack([g*0+s*(X/2-.006), g*(Y/2-.004), g*0+.0044], 1), .0052, 6, 3, 7)]
    S.over = [Strands(A, 641, (1, .10), l, flat=.17, wide=(0, 1., 0), around=10), Strands(W, 642, (.90, .22), l, flat=.17, wide=(1., 0, 0), around=10), Strands(E, 643, (.80, .4), l), Part('box', (X-.02, Y-.02, .0006), lambda p: lie(p+np.array([0, 0, .0030])), 644, mat='straw', edge=.0002, tone=(.60, .4), cracks=0, dents=0, wander=0)]; return [S]
