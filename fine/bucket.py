"""A well bucket: sixteen staves, two forged hoops, a floor, a rope grip through two long staves."""
import math, numpy as np
from fine import Part, Rope, Life, at, nail, noise, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
WOOD, FOOT = 'wood_planks', .060
LIP = -1.15          # the side it is poured over
def life(r, H, T, rad):
    """the numbers are those of bucket.md"""
    L = Life(8); R = L.R; P = lambda a, h, d=0: np.array([(rad(h)+T/2+d)*math.cos(a), (rad(h)+T/2+d)*math.sin(a), h]); out = lambda w, n: (n[:, 0]*w[:, 0]+n[:, 1]*w[:, 1] > 0); ang = lambda w, a: np.abs((np.arctan2(w[:, 1], w[:, 0])-a+math.pi) % (2*math.pi)-math.pi)
    L.add(POLISH, lambda w, n: np.exp(-(ang(w, LIP)/.55)**2)*np.clip((w[:, 2]-H+.030)/.028, 0, 1), .0006)                                                  # 1
    L.add(DARK, lambda w, n: .85*np.exp(-(ang(w, LIP)/.45)**2)*np.clip(noise(w*[1, 1, .05], 75, 5)*1.6+.35, 0, 1)*np.clip((w[:, 2]-.05)/.12, 0, 1)*out(w, n))
    for a in (0, math.pi):                                                                                                                                 # 2
        L.rub([P(a, H+.050, -.03), P(a, H+.050, .004)], .011, 1.0, .0022); L.rub([P(a, H+.062, -.02), P(a, H+.062)], .016, .8)
    L.add(WEAR, lambda w, n: np.clip(1-w[:, 2]/.010, 0, 1)*np.clip(.3+1.6*noise(w, 40, 6), 0, 1), .0022)                                                    # 3
    for _ in range(46):                                                                                                                                    # 4
        a = R.uniform(0, 2*math.pi); h = R.uniform(.03, .22); l = R.uniform(.02, .10); s = R.normal(0, .05); q = P(a, h); e = P(a+s, min(h+l, H)); n = np.array([math.cos(a), math.sin(a), 0]); L.scratch(q, e, R.uniform(.0006, .0012), R.uniform(.0001, .0005), n, R.normal(0, .002), RAW, R.uniform(.35, 1))
    for h0 in (.050, .205): L.add(GRIME, lambda w, n, h0=h0: .95*np.exp(-(np.maximum(np.abs(w[:, 2]-h0)-.013, 0)/.0085)**2)*out(w, n)*np.clip(.9+.6*noise(w, 30, 7), 0, 1)*np.where(np.abs(w[:, 2]-h0) < .0145, .35, 1), 0, .5)      # 5
    L.ground(.030, .8)
    lev = .185; inn = lambda w, n: ~out(w, n) & (np.abs(n[:, 2]) < .7)                                                                                     # 6
    L.add(DARK, lambda w, n: .62*np.clip((lev-w[:, 2])/.012+.3*noise(w, 20, 9), 0, 1)*(inn(w, n) | (w[:, 2] < .05) & (n[:, 2] > .7)), 0, .15)
    for _ in range(60):          # the scoop, always the same way round
        a = R.uniform(0, 2*math.pi); h = R.uniform(.05, .27); l = R.uniform(.02, .11)*R.choice([1, 1, 1, .4]); q = P(a, h, -T); e = P(a+l/r, min(h+R.normal(.2, .35)*l, H), -T); m = a+l/r/2; L.scratch(q, e, R.uniform(.0005, .0009), R.uniform(.0001, .0003), (-math.cos(m), -math.sin(m), 0), R.normal(0, .002), RAW, R.uniform(.3, .9))
    for a in (LIP+.55, 2.2): L.split(P(a, H+.004), P(a+.03, H-R.uniform(.05, .09)), .0012, .004, (math.cos(a), math.sin(a), 0))                             # 7
    L.sun((.2, -.3, 1), .8, lambda w, n: np.clip((w[:, 2]-H+.02)/.02, 0, 1)); return L
def parts():
    R = np.random.default_rng(11); u = lambda a, b: float(R.uniform(a, b)); r, H, T, n = .128, .285, .0165, 16; rad = lambda h: r*(1+.20*h/H); P = []; W = np.array([u(.8, 1.2) for _ in range(n)]); W[8] = W[0]; W *= 2*math.pi/W.sum(); W = W; A = np.cumsum(W)-W/2; A -= A[0]
    for i in range(n):
        ear = i in (0, 8); a = 0 if i == 0 else math.pi if i == 8 else A[i]; L = H+(.062 if ear else u(-.006, .005)+(.005 if i == 13 else 0)); wd = W[i]*r*1.1; g = .0001/r; dr = u(-.0009, .0009)
        if 0 < i < 8: a = math.pi*(W[0]/2+W[1:i].sum()+W[i]/2-W[0]/2+W[0]/2-W[0]/2)/(W[0]/2+W[1:8].sum()+W[8]/2)
        if i > 8: a = math.pi+math.pi*(W[8]/2+W[9:i].sum()+W[i]/2)/(W[8]/2+W[9:].sum()+W[0]/2)
        P.append([i, a, L, wd, g, dr, ear])
    # widths from the neighbours, so that nothing gapes
    an = [q[1] for q in P]; out = []; edge = [(an[i]+(an[(i+1) % n] if i < n-1 else 2*math.pi))/2 for i in range(n)]
    l = life(r, H, T, rad)
    for (i, a, L, wd, g, dr, ear) in P:
        def form(p, L=L, mid=an[i], ear=ear, wd=wd): q = p.copy(); h = p[:, 0]+L/2; d = (mid+math.pi-LIP) % (2*math.pi)-math.pi; q[:, 0] -= (0 if ear else .007*math.exp(-(d/.5)**2)+.0005*np.sin(p[:, 1]*110+i))*np.clip((h-H*.7)/(H*.3), 0, 1); return q
        hi = edge[i]; lo = edge[i-1]-(2*math.pi if i == 0 else 0); mid = (hi+lo)/2; half = (hi-lo)/2+.0005/r
        def warp(p, mid=mid, half=half, L=L, wd=wd, dr=dr):
            h = p[:, 0]+L/2; q = np.where(h < H, h, H+(h-H)*.0); ra = r*(1+.20*q/H)+p[:, 2]+dr; t = mid-p[:, 1]/(wd/2)*half; return np.stack([ra*np.cos(t), ra*np.sin(t), h], 1)
        out.append(Part('box', (L, wd, T), warp, 200+i, wood=WOOD, tone=(1.42, .02) if i == 13 else (u(.62, .98), u(.06, .32)), life=l, form=form, tight=True, back=.8, cracks=int(R.integers(0, 2)), dents=int(R.integers(4, 8)), edge=.0022, segs=9, cross=2, wander=0))
    out.append(Part('cyl', (.015, r*1.02-T/2-.0005), at((0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 0, .026)), 230, wood=WOOD, mat='plank', strip=3, tone=(.75, .1), edge=.0015, around=32, segs=1, rough=.8, cracks=0, life=l))
    a0s = [u(0, 6), u(0, 6)+1]
    for j, h0 in enumerate((.050, .205)):
        ra = r*(1+.20*h0/H)+T/2+.0022; tot = 2*math.pi*ra+.045; w = .027
        def warp(p, h0=h0, ra=ra, tot=tot, a0=a0s[j]): t = p[:, 0]/ra+a0; o = np.clip((p[:, 0]-(tot/2-.060))/.012, 0, 1)*.0031; q = ra+(p[:, 1])*.20*r/H+p[:, 2]+o; return np.stack([q*np.cos(t), q*np.sin(t), h0+p[:, 1]+.0008*np.sin(3*t)], 1)
        b = Part('box', (tot, w, .0030), warp, 240+j, mat='iron', edge=.0009, segs=48, life=l); out.append(b)
        for i, x in enumerate((-.011, .011)): nail(b, tot/2-.022+x, 0, 1, 2400+j*5+i, .0062)
        for i, k in enumerate((2, 6, 11, 14)): nail(b, ((an[k]-a0s[j]+math.pi) % (2*math.pi)-math.pi)*ra, 0, 1, 2450+j*9+i, .0050); nail(out[k], h0-out[k].size[0]/2, 0, -1, 2480+j*9+i, .0046)
    z = H+.036; ro = rad(H); c = lambda s: [(s*(ro+T/2+.0085+.004*t), .0095*math.cos(10*t)*(1-.35*t), z+.0095*math.sin(10*t)*(1-.35*t)) for t in np.linspace(0, 1, 16)]
    top = [((ro-T/2-.004)*math.cos(t), .010*math.sin(2*t+.4), z+.012+.165*math.sin(t)**.85) for t in np.linspace(0, math.pi, 34)]
    L = c(1)[::-1]+[(ro+T/2+.004, 0, z), (ro-T/2-.002, 0, z+.002)]+top[1:-1]+[(-(ro-T/2-.002), 0, z+.002), (-(ro+T/2+.004), 0, z)]+c(-1); out.append(Rope(L, .0072, 510)); out[-1].life = Life(41).rub([(-.045, 0, z+.177), (0, 0, z+.18), (.045, 0, z+.177)], .040, 1.0); return out
