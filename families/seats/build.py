"""Stools and benches: hewn tops on splayed legs that go through the top, wedged. make(seed) -> one object, foot at z 0."""
import math, random
import parts as p, more as m
from mathutils import Vector

def make(seed):
    R = random.Random(seed*5171+9); u = R.uniform; kind = ('stool', 'bench', 'round')[seed % 3]; old = u(0, 1) < .45; dark = u(0, 1) < .4
    c = (.25, .215, .175) if old else (.17, .095, .045) if dark else (.33, .21, .11); wood = p.material('wood_old' if old else 'wood_dark' if dark else 'wood', c, .82); bare = p.material('wood_bare', tuple(min(1, x*1.45) for x in c), .78); B = []; k0 = [seed*41]
    def s(): k0[0] += 1; return k0[0]
    X, Y, H, T = {'stool': (u(.32, .46), u(.24, .32), u(.36, .46), u(.035, .055)), 'bench': (u(.95, 1.9), u(.24, .34), u(.40, .47), u(.045, .065)), 'round': (u(.28, .36),)*2+(u(.24, .46), u(.040, .060))}[kind]
    if kind == 'round':
        r = X/2; e = u(.006, .012); B.append(p.lathe('top', [(r*.86, H-T), (r-e, H-T+.004), (r, H-T+e), (r+.001, H-e), (r-e, H-.001), (r*.7, H-.003), (r*.35, H-.007), (0, H-.008)], wood, steps=56, wobble=.004, seed=s()))
        legs = [(r*.58*math.cos(a), r*.58*math.sin(a), .10*math.cos(a), .10*math.sin(a)) for a in [2*math.pi*k/3+seed for k in range(3)]]
    else:
        n = 1; w = Y
        for k in range(n):
            o = m.plank('top', (w-(.004 if n > 1 else 0), T, X*(1 if n == 1 else u(.985, 1))), wood, bare, (0, 0, 0), s(), worn=u(.1, .4), cuts=(3 if n == 1 else 2, 1, max(8, int(X*20))), split=u(.04, .14) if u(0, 1) < .35 else 0); p.place(o, (0, 0, 0), (90, 0, 0)); p.place(o, (0, 0, 0), (0, 0, 90)); B.append(p.place(o, (0, -Y/2+w*(k+.5), H-T/2)))
        ix = X/2-(.07 if kind == 'stool' else .16); iy = Y/2-.055; f = .035; legs = [(a*ix, b*iy, a*f*1.3, b*f) for a in (-1, 1) for b in (-1, 1)]
    r0 = u(.015, .019); through = u(0, 1) < .6; up = H+.003 if through else H-T*.35; low = []
    for x, y, dx, dy in legs:
        a = Vector((x+dx, y+dy, 0)); b = Vector((x, y, up)); L = 14; P = [a.lerp(b, j/L)+Vector((.0025*m.n1(j*.5, s()), .0025*m.n1(j*.5+9, seed), 0))*(0 < j < L) for j in range(L+1)]
        B.append(p.tube('leg', P, [r0*(.86+.42*math.sin(math.pi*min(1, j/L*1.15))**1.5*.6)*(1 if j < L else .93) for j in range(L+1)], wood, steps=12, wobble=.0009, seed=s())); low.append((a, b))
        if through: o = p.board('wedge', (.005, r0*1.7, .012), bare, (x, y, H+.001), (0, 0, u(-8, 8)), round_edge=.001); B.append(o)
    def rung(i, j, t, r=.0105):
        a, b = low[i][0].lerp(low[i][1], t), low[j][0].lerp(low[j][1], t); d = (b-a).normalized(); n = 10; B.append(p.tube('rung', [a-d*.010+(b-a+d*.020)*k/n for k in range(n+1)], [r*(.8+.35*math.sin(math.pi*k/n)) for k in range(n+1)], wood, steps=10, wobble=.0008, seed=s()))
    if kind == 'round':
        if u(0, 1) < .6: rung(0, 1, .42); rung(1, 2, .50); rung(2, 0, .46)
    elif kind != 'stool' or u(0, 1) < .6:
        z = u(.28, .42); rung(0, 1, z, .012); rung(2, 3, z, .012)
        a = (low[0][0].lerp(low[0][1], z)+low[1][0].lerp(low[1][1], z))/2; b = (low[2][0].lerp(low[2][1], z)+low[3][0].lerp(low[3][1], z))/2; n = 16; q = .013; B.append(p.tube('stretcher', [a+(b-a)*k/n+Vector((0, .003*m.n1(k*.4, seed), 0)) for k in range(n+1)], q, wood, steps=10, wobble=.0012, seed=s()))
    return p.join(B, 'x'), dict(kind=kind, old=old, dark=dark, through=through)
