"""A market crate: rough boards nailed to corner posts, battens, rope handles. Open at the top."""
import math, numpy as np
from fine import Part, Rope, at, nail
WOOD, FOOT = 'wood_planks', .055
def parts():
    R = np.random.default_rng(5); u = lambda a, b: float(R.uniform(a, b)); X, Y, H, T, n = .74, .46, .44, .019, 4; q = .036; P = []; w = (H-.012-.004*(n-1))/n; k = [100]; use = list(R.permutation(9))
    def add(size, x, y, z, o, nails=(), down=(0, -1), **a):
        k[0] += 1; b = Part('box', size, at(x, y, z, o, u(-.0012, .0012), u(-.35, .35), size[0]), k[0], wood=WOOD, strip=int(use[k[0] % 9]), tone=(u(.55, .98), u(.12, .42)), nails=nails, cracks=int(R.integers(1, 4)), dents=int(R.integers(6, 14)), edge=.0028, **{'segs': int(size[0]/.036), **a}); b.down = down; P.append(b)
        for i, (nx, ny, nz) in enumerate(nails): nail(b, nx, ny, nz, k[0]*10+i)
    for i in range(n):
        z = .012+w/2+i*(w+.004); d = u(-.003, .003)
        for s in (-1, 1):
            L = X+u(-.006, .008); N = [(e*(X/2-T-q/2)+u(-.004, .004), f*w*.27+u(-.006, .006), 1) for e in (-1, 1) for f in (-1, 1)]; add((L, w, T), (-s, 0, 0), (0, 0, 1), (0, s, 0), (d, s*(Y/2-T/2), z), N)
            L = Y-2*T-.002; N = [(e*(L/2-q/2)+u(-.004, .004), f*w*.27+u(-.006, .006), 1) for e in (-1, 1) for f in (-1, 1)]; add((L, w, T), (0, s, 0), (0, 0, 1), (s, 0, 0), (s*(X/2-T/2), 0, z), N)
    for a in (-1, 1):
        for b in (-1, 1): add((H-.03, q, q), (0, 0, 1), (1, 0, 0), (0, 1, 0), (a*(X/2-T-q/2-.0008), b*(Y/2-T-q/2-.0008), .012+(H-.03)/2), segs=8)
    m = 4; bw = (Y-2*T-.004)/m-.003
    for i in range(m): add((X-2*T-.004, bw, .016), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, -(Y-2*T-.004)/2+(bw+.003)*(i+.5), .022), segs=12)
    for a in (-1, 1): add((Y*.97, .055, .018), (0, 1, 0), (-1, 0, 0), (0, 0, 1), (a*X*.31, 0, .0045), segs=12)
    for a in (-1, 1):
        x = a*(X/2+.0045); z = H*.70; h = .085; L = []
        for t in np.linspace(0, 1, 15)[::-1]: L.append((a*(X/2+.013), -h-.013*math.cos(9.5*t), z+.013*math.sin(9.5*t)-.002))
        L = L[:-1]+[(x+a*(.010+.030*math.sin(math.pi*t)), -h+2*h*t, z-.075*math.sin(math.pi*t)**.75) for t in np.linspace(0, 1, 22)]+[(a*(X/2+.013), h+.013*math.cos(9.5*t), z+.013*math.sin(9.5*t)-.002) for t in np.linspace(0, 1, 15)[1:]]
        P.append(Rope(L, .0078, 500+a, u(.9, 1.1)))
    return P
