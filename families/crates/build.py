"""Crates and slatted boxes: boards on corner posts, pegged; open, lidded, with rope handles. make(seed) -> one object, foot at z 0."""
import math, random
import parts as p, more as m

def make(seed):
    R = random.Random(seed*2753+11); u = R.uniform; kind = ('crate', 'slats')[seed % 2]; old = u(0, 1) < .4
    c = (.26, .225, .18) if old else (.34, .215, .11); wood = p.material('wood_old' if old else 'wood', c, .85); bare = p.material('wood_bare', tuple(min(1, x*1.4) for x in c), .8); rope = p.material('cord', (.40, .31, .18), .95); B = []; k0 = [seed*29]
    def s(): k0[0] += 1; return k0[0]
    X, Y, H = {'crate': (u(.55, .95), u(.42, .62), u(.38, .60)), 'slats': (u(.50, .75), u(.36, .48), u(.26, .42))}[kind]; T = u(.016, .022); q = u(.032, .042)
    def bd(L, w, at, ax, thick=T):
        """a board of length L and width w; ax: 'x' along the front, 'y' along the side, 'fx' lying flat along x, 'fy' flat along y"""
        o = m.plank('b', (w, thick, L), wood, bare, (0, 0, 0), s(), worn=u(.1, .4), cuts=(1, 1, max(5, int(L*16))), split=u(.03, .10) if u(0, 1) < .12 else 0); p.place(o, (0, 0, 0), (0, 90, 0))
        if ax in ('fx', 'fy'): p.place(o, (0, 0, 0), (90, 0, 0))
        if ax in ('y', 'fy'): p.place(o, (0, 0, 0), (0, 0, 90))
        B.append(p.place(o, at)); return o
    def peg(x, y, z, turn): B.append(p.lathe('peg', [(.0058, -.006), (.0062, .0022), (0, .0028)], bare, (x, y, z), turn, steps=8))
    z0 = .018
    for a in (-1, 1):
        for b in (-1, 1): o = p.board('post', (q, q, H-.006), wood, (a*(X/2-T-q/2+.001), b*(Y/2-T-q/2+.001), H/2-.003), round_edge=.003, cuts=5, wobble=.0012, seed=s()); B.append(o)
    n = {'crate': max(2, round(H/.15)), 'slats': max(2, round(H/.12))}[kind]; gap = .030 if kind == 'slats' else .0025; w = (H-z0-gap*(n-1))/n
    for k in range(n):
        z = z0+w/2+k*(w+gap)+u(-.001, .001)
        for b in (-1, 1): bd(X+u(-.004, .008), w-.001, (0, b*(Y/2-T/2), z), 'x'); [peg(a*(X/2-T-q/2), b*(Y/2-.0005), z+d*w*.25, (90 if b < 0 else -90, 0, 0)) for a in (-1, 1) for d in ((-1, 1) if w > .07 else (0,))]
        for a in (-1, 1): bd(Y-2*T+.003, w-.001, (a*(X/2-T/2), 0, z), 'y'); [peg(a*(X/2-.0005), b*(Y/2-T-q/2), z+d*w*.25, (0, 90 if a > 0 else -90, 0)) for b in (-1, 1) for d in ((-1, 1) if w > .07 else (0,))]
    nf = max(2, round((Y-2*T)/.14)); wf = (Y-2*T+.002)/nf
    for k in range(nf): bd(X-2*T+.003, wf-.002, (0, -Y/2+T-.001+wf*(k+.5), z0+T/2), 'fx')
    for a in (-1, 1): bd(Y*.98, .045, (a*X*.30, 0, z0-.006), 'fy', .014)
    lid = kind == 'crate' and u(0, 1) < .5; off = 0
    if lid:
        nl = 3 if Y < .5 else 4; wl = (Y+.03)/nl; off = u(.03, .11) if kind == 'crate' and u(0, 1) < .4 else 0; tilt = u(-6, 6) if off else 0; L0 = len(B)
        for k in range(nl): bd(X+.03, wl-.003, (0, -Y/2-.015+wl*(k+.5), H+T/2-.001), 'fx')
        for a in (-1, 1): bd(Y+.02, .055, (a*X*.33, 0, H+T*1.35), 'fy', T*.8); [peg(a*X*.33+u(-.01, .01), -Y/2-.015+wl*(k+.5), H+T*1.75, (0, 0, 0)) for k in range(nl)]
        for o in B[L0:]: p.place(o, (off*.4, off, 0), (0, 0, tilt))
    if kind == 'crate' and u(0, 1) < .85:       # rope through two holes at each end, knots inside
        hz = H*.66; hw = min(.075, Y*.18); sag = min(.075, hz-z0-.02)
        for a in (-1, 1):
            x = a*(X/2-T-.004); out = a*(X/2+.013); C = [(x, -hw, hz), (a*(X/2+.004), -hw, hz)]+[(out+a*.012*math.sin(math.pi*t/10), -hw+2*hw*t/10, hz-sag*math.sin(math.pi*t/10)**.8) for t in range(1, 10)]+[(a*(X/2+.004), hw, hz), (x, hw, hz)]
            B.append(p.tube('rope', C, .0085, rope, steps=9, wobble=.0012, seed=s()))
            for b in (-1, 1): B.append(p.lathe('knot', [(.004, -.013), (.015, -.007), (.017, 0), (.014, .008), (0, .013)], rope, (x-a*.008, b*hw, hz), (0, 90, 0), steps=12, wobble=.003, seed=s()))
    return p.join(B, 'x'), dict(kind=kind, old=old, lid=lid, pushed=bool(off))
