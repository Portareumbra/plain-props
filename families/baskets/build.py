"""Woven baskets with goods: real withes that go over and under the stakes. make(seed) -> one object, foot at z 0."""
import math, random
import parts as p, more as m
from mathutils import Vector
W = {'pale': (.47, .34, .17), 'brown': (.24, .135, .062), 'grey': (.30, .27, .21)}

def make(seed):
    R = random.Random(seed*6151+5); u = R.uniform; kind = ('round', 'wide', 'tall', 'tub')[seed % 4]; c = R.choice(('pale', 'pale', 'brown', 'grey'))
    wil = p.material('willow_'+c, p.tint(W[c], u(.85, 1.15)), .75); second = p.material('willow_brown', W['brown'], .75) if u(0, 1) < .45 else wil
    H, r0, r1 = {'round': (u(.18, .27), u(.13, .18), u(.18, .25)), 'wide': (u(.11, .17), u(.17, .25), u(.25, .36)), 'tall': (u(.36, .55), u(.13, .18), u(.17, .24)), 'tub': (u(.25, .36), u(.19, .25), u(.21, .28))}[kind]
    belly = u(0, .10); th = u(.0036, .0048) if H < .35 else u(.0048, .0058); B = []; ov = u(0, .05); ph = u(0, 6)
    def rad(z): t = z/H; return r0+(r1-r0)*t+r0*belly*math.sin(math.pi*min(1, t))
    def pt(a, z, d=0.0): r = rad(z)*(1+ov*math.cos(2*a+ph)+.018*m.n1(a*1.3+3, seed))+d; return (r*math.cos(a), r*math.sin(a), z)
    S = int(2*math.pi*(r0+r1)/2/u(.040, .052)); S += 1-S % 2                       # odd number of stakes: each round goes the other way over them
    lineA = [0.0, H*.05]
    inside = p.material('basket_inside', (.10, .065, .035), .95)
    # thin closed skin behind the weave, so that nobody looks through it by accident
    B.append(m.pot('skin', [(rad(z)-th*.7, z+.004) for z in [H*k/12*.97 for k in range(13)]], .004, inside, steps=48, ridge=0, oval=0, seed=0, floor=.012))
    for v in B[0].data.vertices: a = math.atan2(v.co.y, v.co.x); k = 1+ov*math.cos(2*a+ph)+.018*m.n1(a*1.3+3, seed); v.co.x *= k; v.co.y *= k
    for k in range(S):
        a = 2*math.pi*k/S; P = [pt(a+.012*m.n1(z*9+k, 3), z) for z in [.003+(H+.004)*j/9 for j in range(10)]]; B.append(p.tube('stake', P, th*.95, wil, steps=6))
    row = th*2.05; n = int((H-.012)/row); per = 4; strip = R.randint(0, n//2)
    for i in range(n):
        z = th+i*row; N = S*per; P = []
        for k in range(N): a = 2*math.pi*k/N; e = math.cos(S*a/2+math.pi*0)*0; w = math.cos(math.pi*k/per+math.pi*i); P.append(pt(a, z+.0011*m.n1(a*3+i*7, seed+2), th*1.25*w))
        # an odd number of stakes cannot close with an even wave: hide the change between two stakes
        for k in range(per): t = k/per; P[k] = pt(2*math.pi*k/N, P[k][2], th*1.25*(math.cos(math.pi*k/per+math.pi*i)*t+(1-t)*math.cos(math.pi*(k+N)/per+math.pi*i)))
        B.append(m.ring('withe', P, th, second if strip <= i < strip+3 else wil, 5))
    # twisted rim, and one round at the foot
    for z, q in ((H, 1.35), (th*1.1, 1.05)):
        for s in range(3): N = 150; B.append(m.ring('rim', [pt(2*math.pi*k/N, z+th*1.0*math.sin(2*math.pi*(k*17/N+s/3)), th*1.15*math.cos(2*math.pi*(k*17/N+s/3))) for k in range(N)], th*q*.92, wil, 5))
    B.append(p.lathe('base', [(r0*.96, 0), (r0*.98, .006), (0, .0065)], wil, steps=40))
    grip = R.choice(('none', 'ears', 'ears', 'hoop')) if kind != 'wide' else R.choice(('none', 'ears')); top = 0
    def twist(L, name):
        for s in range(2):
            P = []
            for j, q in enumerate(L):
                q = Vector(q); d = (Vector(L[min(j+1, len(L)-1)])-Vector(L[max(j-1, 0)])).normalized(); a = d.orthogonal().normalized() if abs(d.y) > .9 else d.cross(Vector((0, 1, 0))).normalized(); b = d.cross(a); t = j*.62+s*math.pi; P.append(q+(a*math.cos(t)+b*math.sin(t))*th*1.05)
            B.append(p.tube(name, P, th*1.15, wil, steps=6))
    if grip == 'hoop':
        h = r1*u(1.0, 1.3); x0 = Vector(pt(0, H*.80)); x1 = Vector(pt(math.pi, H*.80)); twist([(x0.x*math.cos(t*math.pi/40) if t <= 20 else -x1.x*math.cos(t*math.pi/40), 0, H*.80+(h+H*.2)*math.sin(t*math.pi/40)) for t in range(41)], 'hoop')
    if grip == 'ears':
        for s in (0, math.pi):
            w = min(.075, r1*.4); r = Vector(pt(s, H)).length_squared**.5; r = math.hypot(*pt(s, H)[:2]); twist([(math.cos(s)*(r+.028*math.sin(t*math.pi/24)), w*math.cos(t*math.pi/24)*(1 if s == 0 else -1), H-.012+.075*math.sin(t*math.pi/24)) for t in range(25)], 'ear')
    goods = R.choice(('figs', 'apples', 'onions', 'eggs', 'bread', 'olives', 'empty')) if kind != 'tall' else R.choice(('bread', 'empty', 'onions', 'apples'))
    if goods != 'empty':
        zf = H*u(.74, .90); rf = rad(zf)-th*.7-.002; col = {'figs': ('fig', (.085, .035, .065), .55), 'apples': ('apple', (.36, .075, .03), .35), 'onions': ('onion', (.46, .22, .09), .4), 'eggs': ('egg', (.66, .53, .38), .6), 'bread': ('crust', (.40, .20, .065), .9), 'olives': ('olive', (.10, .11, .03), .35)}[goods]
        mat = p.material(*col); stalk = p.material('stalk', (.20, .14, .06), .9)
        s = {'figs': .023, 'apples': .033, 'onions': .034, 'eggs': .025, 'bread': .075, 'olives': .0105}[goods]
        if goods == 'bread': s = min(s, rf*.52)
        count = max(5, min(110 if goods != 'olives' else 420, int((rf/s)**2*.98)))
        SH = {'figs': [(0, -1), (.62, -.82), (.98, -.30), (.88, .22), (.46, .72), (.20, 1.05), (.12, 1.30), (0, 1.32)], 'apples': [(0, -.72), (.42, -.88), (.88, -.55), (1, .05), (.84, .62), (.42, .84), (0, .62)], 'onions': [(0, -.86), (.50, -.80), (.97, -.25), (.95, .15), (.55, .62), (.18, .92), (.10, 1.5), (0, 1.52)], 'eggs': [(0, -1), (.55, -.80), (.86, -.25), (.82, .25), (.52, .85), (.25, 1.10), (0, 1.16)], 'olives': [(0, -1.2), (.60, -.9), (.85, 0), (.60, .9), (0, 1.2)]}
        def one(i, a, t):
            k = 1+.13*m.n1(i*1.37, seed+4)
            if goods == 'bread':
                b = p.lathe('b', [(0, -.40*s), (.80*s, -.36*s), (1.0*s, -.12*s), (.93*s, .16*s), (.55*s, .40*s), (0, .47*s)], mat, steps=28, wobble=.004, seed=seed+i)
                for v in b.data.vertices:       # cut in eight parts, as loaves were
                    if v.co.z > 0: q = math.atan2(v.co.y, v.co.x)*4; v.co.z -= .13*s*max(0, 1-abs(math.sin(q))*3.2)*min(1, math.hypot(v.co.x, v.co.y)/(s*.3))
                return p.place(b, a, (t[0]*.12, t[1]*.12, t[2]))
            return p.place(p.lathe('g', [(r*s*k, z*s*k) for r, z in SH[goods]], mat, steps=14 if s > .02 else 8, wobble=.0015 if s > .02 else 0, seed=seed+i), a, t)
        heap = m.pile(rf, zf-s*.7, rf*u(.16, .30), s, count, one, mat, rad(zf-s*.7-.03)-th*.7-.002)
        for q in heap:                                       # the heap follows the crooked wall of the basket
            mid = sum((v.co for v in q.data.vertices), Vector())/len(q.data.vertices)
            for v in q.data.vertices: a = math.atan2(v.co.y, v.co.x) if q is heap[0] else math.atan2(mid.y, mid.x); k = ov*math.cos(2*a+ph)+.018*m.n1(a*1.3+3, seed); w = v.co if q is heap[0] else mid; v.co.x += w.x*k; v.co.y += w.y*k
        B += heap
    o = p.join(B, 'x'); return o, dict(kind=kind, handle=grip, goods=goods, willow=c)
