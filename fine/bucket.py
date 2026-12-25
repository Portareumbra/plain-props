"""A well bucket: sixteen staves, two forged hoops, a floor, a rope grip through two long staves."""
import math, numpy as np
from fine import Part, Rope, at, nail
WOOD, FOOT = 'wood_planks', .060
def parts():
    R = np.random.default_rng(11); u = lambda a, b: float(R.uniform(a, b)); r, H, T, n = .128, .285, .0165, 16; rad = lambda h: r*(1+.20*h/H); P = []; W = np.array([u(.8, 1.2) for _ in range(n)]); W[8] = W[0]; W *= 2*math.pi/W.sum(); W = W; A = np.cumsum(W)-W/2; A -= A[0]
    for i in range(n):
        ear = i in (0, 8); a = 0 if i == 0 else math.pi if i == 8 else A[i]; L = H+(.062 if ear else u(-.004, .003)); wd = W[i]*r*1.1; g = .0011/r; dr = u(-.0009, .0009)
        if 0 < i < 8: a = math.pi*(W[0]/2+W[1:i].sum()+W[i]/2-W[0]/2+W[0]/2-W[0]/2)/(W[0]/2+W[1:8].sum()+W[8]/2)
        if i > 8: a = math.pi+math.pi*(W[8]/2+W[9:i].sum()+W[i]/2)/(W[8]/2+W[9:].sum()+W[0]/2)
        P.append([i, a, L, wd, g, dr, ear])
    # widths from the neighbours, so that nothing gapes
    an = [q[1] for q in P]; out = []; edge = [(an[i]+(an[(i+1) % n] if i < n-1 else 2*math.pi))/2 for i in range(n)]
    for (i, a, L, wd, g, dr, ear) in P:
        hi = edge[i]; lo = edge[i-1]-(2*math.pi if i == 0 else 0); mid = (hi+lo)/2; half = (hi-lo)/2-g/2
        def warp(p, mid=mid, half=half, L=L, wd=wd, dr=dr):
            h = p[:, 0]+L/2; q = np.where(h < H, h, H+(h-H)*.0); ra = r*(1+.20*q/H)+p[:, 2]+dr; t = mid-p[:, 1]/(wd/2)*half; return np.stack([ra*np.cos(t), ra*np.sin(t), h], 1)
        out.append(Part('box', (L, wd, T), warp, 200+i, wood=WOOD, tone=(u(.62, 1.05), u(0, .22)), cracks=int(R.integers(0, 3)), dents=int(R.integers(4, 8)), edge=.0022, segs=9, cross=2, wander=.0004))
    out.append(Part('cyl', (.015, r*1.02-T/2-.0005), at((0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 0, .026)), 230, wood=WOOD, mat='plank', strip=3, tone=(.75, .1), edge=.0015, around=32, segs=1, rough=.8, cracks=0))
    for j, h0 in enumerate((.050, .205)):
        ra = r*(1+.20*h0/H)+T/2+.0022; tot = 2*math.pi*ra+.045; w = .027
        def warp(p, h0=h0, ra=ra, tot=tot, a0=u(0, 6)+j): t = p[:, 0]/ra+a0; o = np.clip((p[:, 0]-(tot/2-.060))/.012, 0, 1)*.0031; q = ra+(p[:, 1])*.20*r/H+p[:, 2]+o; return np.stack([q*np.cos(t), q*np.sin(t), h0+p[:, 1]+.0008*np.sin(3*t)], 1)
        b = Part('box', (tot, w, .0030), warp, 240+j, mat='iron', edge=.0009, segs=48); out.append(b)
        for i, x in enumerate((-.011, .011)): nail(b, tot/2-.022+x, 0, 1, 2400+j*5+i, .0050)
    z = H+.036; ro = rad(H); c = lambda s: [(s*(ro+T/2+.0085+.004*t), .0095*math.cos(10*t)*(1-.35*t), z+.0095*math.sin(10*t)*(1-.35*t)) for t in np.linspace(0, 1, 16)]
    top = [((ro-T/2-.004)*math.cos(t), .010*math.sin(2*t+.4), z+.012+.165*math.sin(t)**.85) for t in np.linspace(0, math.pi, 34)]
    L = c(1)[::-1]+[(ro+T/2+.004, 0, z), (ro-T/2-.002, 0, z+.002)]+top[1:-1]+[(-(ro-T/2-.002), 0, z+.002), (-(ro+T/2+.004), 0, z)]+c(-1); out.append(Rope(L, .0072, 510)); return out
