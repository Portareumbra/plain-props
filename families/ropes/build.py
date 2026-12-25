"""Coils of laid rope: flat spiral, stacked coil, hank tied in the middle. Three strands, really laid. make(seed) -> one object, foot at z 0."""
import math, random
import parts as p, more as m
from mathutils import Vector
C = {'hemp': (.41, .32, .19), 'grey': (.33, .30, .25), 'tar': (.075, .052, .034)}

def make(seed):
    R = random.Random(seed*4603+17); u = R.uniform; kind = ('flat', 'stack', 'hank')[seed % 3]; c = R.choice(('hemp', 'hemp', 'grey', 'tar')); mat = p.material('rope_'+c, tuple(x*u(.9, 1.1) for x in C[c]), .92); B = []; r = {'flat': u(.011, .018), 'stack': u(.012, .021), 'hank': u(.008, .012)}[kind]
    def laid(L, r, closed=False):
        """L = dense middle line; three strands turn round it"""
        P = [Vector(q) for q in L]; D = [0]
        for a, b in zip(P, P[1:]): D.append(D[-1]+(b-a).length)
        T = D[-1]; lay = r*7.5; n = max(12, int(T/(lay/9))); Q = []; j = 0
        for k in range(n+1):
            d = T*k/n
            while j < len(D)-2 and D[j+1] < d: j += 1
            t = (d-D[j])/max(1e-9, D[j+1]-D[j]); Q.append(P[j].lerp(P[j+1], min(1, max(0, t))))
        up = Vector((0, 0, 1)); S = [[], [], []]
        for k, q in enumerate(Q):
            d = (Q[min(k+1, n)]-Q[max(k-1, 0)]).normalized(); e = d.cross(up); e = e.normalized() if e.length > .15 else d.orthogonal().normalized(); f = e.cross(d)
            for i in range(3): a = 2*math.pi*(k/9+i/3); S[i].append(q+(e*math.cos(a)+f*math.sin(a))*r*.50)
        for i in range(3): B.append(p.tube('strand', S[i], r*.56, mat, steps=6))
    if kind == 'flat':
        r0 = u(.035, .07); n = R.randint(5, 9); N = n*40; g = r*2.02; L = []
        for k in range(N+1): a = 2*math.pi*k/40; q = r0+g*k/40; e = 1+.02*m.n1(a*.3, seed); L.append((q*e*math.cos(a), q*e*math.sin(a), r+.0015*m.n1(a, seed+1)))
        a0 = 2*math.pi*n; q = r0+g*n; tail = u(.15, .45); d = u(.15, .6)
        for k in range(1, 15): t = k/14; a = a0+t*tail/q; w = q+d*.25*t*t; L.append((w*math.cos(a), w*math.sin(a), r))
        laid(L, r)
    elif kind == 'stack':
        q = u(.15, .27); n = R.randint(4, 8); rows = R.randint(2, 3); L = []; h = r*1.78; i = 0
        for z in range(n):
            for w in (range(rows) if z % 2 == 0 else reversed(range(rows))):
                for k in range(36): t = k/36; a = 2*math.pi*t; rr = q+w*r*2.0+(r if z % 2 else 0)*.35; L.append(Vector((rr*(1+.018*m.n1(a+z*3+w, seed))*math.cos(a), rr*(1+.018*m.n1(a+z*3+w, seed))*math.sin(a), r+z*h+.0018*m.n1(a*2+z, seed+4))))
        for _ in range(3): L = [L[0]]+[(a+b*2+c)/4 for a, b, c in zip(L, L[1:], L[2:])]+[L[-1]]      # the change from turn to turn goes softly
        laid(L, r)
        if u(0, 1) < .7:                                          # held by two or three short ties round the whole ring
            for k in range(R.randint(2, 3)):
                a = 2*math.pi*(k/3+u(-.05, .05)); w = rows*r*2; H = n*h+r; mid = q+(rows-1)*r+r*.2; t = Vector((-math.sin(a), math.cos(a), 0)); o = Vector((math.cos(a), math.sin(a), 0)); lace = []
                for j in range(40): b = 2*math.pi*j/40; f = lambda x: math.copysign(abs(x)**.55, x); lace.append(o*(mid+(w/2+r*.22)*f(math.cos(b)))+Vector((0, 0, max(.006, H/2+(H/2+r*.12)*f(math.sin(b)))))+t*.006*math.sin(b*2))
                B.append(m.ring('tie', lace, .0055, mat, 6))
    else:
        L = []; X = u(.20, .32); Y = u(.045, .07); n = R.randint(5, 8); w = r*2.0
        for z in range(n):
            for k in range(44):
                a = 2*math.pi*k/44; lay = (z+k/44); ring = lay % 3; x = (X+ring*w*.95)*math.cos(a); y = (Y+ring*w*.95)*math.sin(a); pinch = 1-.42*math.exp(-(x/(X*.30))**2); L.append(Vector((x, y*pinch, r+(lay//3)*w*.90+.002*m.n1(a+z, seed))))
        for _ in range(3): L = [L[0]]+[(a+b*2+c)/4 for a, b, c in zip(L, L[1:], L[2:])]+[L[-1]]
        laid(L, r); H = r*2+((n-1)//3)*w*.9; W = (Y+2*w*.95)*.58+r*1.35; K = R.randint(4, 6)
        for k in range(K):
            x = (k-(K-1)/2)*r*1.25; B.append(m.ring('tie', [(x+.002*math.sin(j), W*math.copysign(abs(math.cos(2*math.pi*j/30))**.7, math.cos(2*math.pi*j/30)), max(r*.55, H/2+(H/2+r*.5)*math.copysign(abs(math.sin(2*math.pi*j/30))**.7, math.sin(2*math.pi*j/30)))) for j in range(30)], r*.62, mat, 7))
    return p.join(B, 'x'), dict(kind=kind, colour=c, thick_mm=round(r*2000))
