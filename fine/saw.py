"""A frame saw lying flat: two arms, a stretcher, a toothed blade, a twisted cord with its toggle."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, nail, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench
WOOD, FOOT = 'wood_planks', 0
W, Z, N = .66, .0182, 78
def life():
    L = Life(35); L.rub([(-W/2, -.16, Z), (-W/2, -.06, Z)], .028, 1.0).rub([(W/2, -.15, Z), (W/2, -.06, Z)], .028, .6)                                                                                        # 1
    L.add(WEAR, lambda w, n: np.clip((-.172-w[:, 1])/.010, 0, 1)*(np.abs(w[:, 0]) < W/2-.03)*np.clip(.7+.5*noise(w*[.2, 1, 1], 60, 3), 0, 1)).add(POLISH, lambda w, n: .7*(np.abs(w[:, 0]) < W/2-.05)*(w[:, 1] < -.14)*np.clip(.6+noise(w*[.15, 1, 1], 60, 4), 0, 1))   # 2
    return L.add(GRIME, lambda w, n: .3*np.clip(.3+noise(w, 14, 5), 0, 1))
def parts():
    B = Bench(35, life(), tone=(.70, .95), grey=(.03, .15))
    for a in (-1, 1):
        def form(p, a=a): q = p.copy(); t = p[:, 0]/.40; k = 1-.38*np.clip(np.abs(t)*2-.15, 0, 1)**1.2; q[:, 1] = p[:, 1]*k+.016*(2*t)**2; return q
        B.board((.40, .044, .024), (a*W/2, .0, Z), (0, 1, 0), (-a*1., 0, 0) if a > 0 else (1, 0, 0), form=form if a < 0 else (lambda p, f=form: f(p)), segs=18, cross=3, edge=.006, strip=(2, 6)[a > 0], cracks=0)
        q = B.P[-1]; lo = q.warp
        B.pole((a*(W/2-.030), -.166, Z), (a*(W/2+.040), -.166, Z), .0062, .0078, 0, 0, around=10, segs=3, dents=1, edge=.002)
    B.board((W-.030, .030, .018), (0, .0, Z), (1, 0, 0), (0, 1, 0), segs=16, edge=.005, strip=5, cracks=1)
    L = W-.050; b = B.iron([(-L/2, -.166, Z), (L/2, -.166, Z)], (0, 1, 0), .032, .0016, segs=2*N, edge=.0004); f0 = b.warp
    def warp(p): q = f0(p); x = np.clip((p[:, 0]+L/2)/L, 0, 1)*N; f = np.abs((x % 1)*2-1); lo = np.clip(-p[:, 1]/.016, 0, 1); m = (np.abs(p[:, 0]) < L/2-.02); q[:, 1] += np.where(p[:, 1] < 0, .0044*f*lo**3*m, 0); q[:, 2] += .0007*np.sign(np.sin(math.pi*x))*lo**4*m; return q          # teeth, set left and right
    b.warp = warp; y = .172
    for s in (0, 1): r = Rope([(x, y+.0042*math.sin(x*70+s*math.pi), Z+.0042*math.cos(x*70+s*math.pi)) for x in np.linspace(-W/2+.008, W/2-.008, 90)], .0034, 8800+s, .95); r.life = Life(9).add(GRIME, lambda w, n: .4*np.clip(.4+noise(w, 40, 2), 0, 1)); B.add(r)
    for a in (-1, 1): r = Rope(turns((a*(W/2-.0115), y, Z), (.0195, 0, 0), (0, 0, .0148), 3, (0, .0068, 0), .7, 20), .0034, 8810+a, .95); B.add(r)
    B.board((.175, .017, .007), (.02, y-.062, Z), (.10, 1, 0), (-1, .10, 0), segs=8, edge=.003, tone=(1.05, .03), cracks=0, tool='knife'); return B.P
