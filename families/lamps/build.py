"""Plain clay oil lamps: an open saucer with a pinched lip, a round closed lamp with nozzle and handle. With wick and soot. Foot at z 0. make(seed) -> one object."""
import math, random
import parts as p, more as m
from mathutils import Vector

def make(seed):
    R = random.Random(seed*4057+1); u = R.uniform; kind = ('closed', 'saucer')[seed % 2]; k0 = [seed*29]; B = []
    def s(): k0[0] += 1; return k0[0]
    tone, c = R.choice((('clay_red', (.42, .17, .085)), ('clay_buff', (.55, .40, .25)), ('clay_dark', (.075, .06, .05)))); clay = p.material(tone, c, .62 if tone == 'clay_dark' else .8); soot = p.material('soot', (.02, .017, .015), .95); wick = p.material('wick', (.45, .38, .28), .95)
    def flame_place(a, z, d, r, z1):
        """nozzle: a short thick tube out of the body, widening at the end, with a black mouth and a wick"""
        e = Vector((math.cos(a), math.sin(a), 0)); P = [e*(d+k)+Vector((0, 0, z+h)) for k, h in ((-r*1.2, -.002), (r*.3, 0), (r*1.3, .001), (r*2.1, .002), (r*2.7, .0025), (r*3.0, .003))]; B.append(p.tube('nozzle', P, [r*1.25, r*1.08, r, r*1.02, r*.9, r*.55], clay, steps=20, flat=1.12, wobble=.0008, seed=s()))
        t = e*(d+r*2.0)+Vector((0, 0, z+r*.80)); o = p.lathe('mouth', [(r*.62, -.003), (r*.66, .0016), (r*.5, .0030), (0, .0022)], soot, steps=22, wobble=.0006, seed=s()); B.append(p.place(o, t)); B.append(p.tube('wick', [t+Vector((0, 0, -.002)), t+e*.002+Vector((0, 0, .004)), t+e*.005+Vector((0, 0, .009))], [.0022, .0021, .0014], wick, steps=8, seed=s()))
    if kind == 'saucer':
        r = u(.045, .065); h = r*u(.42, .56); L = m.smooth([(r*.42, 0), (r*.52, h*.12), (r*.86, h*.55), (r, h)], 9); o = m.pot('bowl', L, .0042, clay, steps=84, ridge=.0003, oval=.01, seed=seed, floor=.005); w = u(.42, .58); a0 = 0
        for v in o.data.vertices:                                 # the lip is pinched into a spout
            q = math.atan2(v.co.y, v.co.x); d = math.hypot(v.co.x, v.co.y); t = max(0, v.co.z/h)**1.6*max(0, 1-(abs(q)/w))**1.4 if d > 1e-4 else 0
            side = max(0, v.co.z/h)**1.6*math.exp(-((abs(q)-w)/.28)**2) if d > 1e-4 else 0; k = 1+.30*t-.13*side; v.co.x *= k; v.co.y *= k; v.co.z += h*(.10*side-.03*t)
        B.append(o); x = r*1.17; B.append(p.tube('wick', [Vector((r*.42, 0, h*.34)), Vector((r*.75, .002, h*.60)), Vector((r*1.02, 0, h*.93)), Vector((x+.008, 0, h*1.03+.004))], [.0030, .0030, .0028, .0016], soot, steps=8, seed=s()))
        oil = p.material('oil', (.20, .13, .03), .12); rr = r*.80; B.append(p.lathe('oil', [(r*.50, h*.22), (rr, h*.52), (rr*.98, h*.53), (0, h*.53)], oil, steps=48, seed=s()))
        if u(0, 1) < .5: B.append(m.handle('ear', (-r*.94, 0, h*.86), (-r*.60, 0, h*.30), r*.42, clay, r=.0052, seed=s()))
    else:
        r = u(.036, .048); h = r*u(.72, .95); z0 = 0
        f = r*.24; L = m.smooth([(r*.50, z0), (r*.62, z0+h*.06), (r*.97, z0+h*.42), (r, z0+h*.56), (r*.80, z0+h*.86), (r*.46, z0+h*.96), (f*1.45, z0+h*1.0), (f*1.4, z0+h*1.05), (f*1.12, z0+h*1.05), (f, z0+h*.98), (f*.96, z0+h*.90)], 6); B.append(p.lathe('body', L, clay, steps=64, wobble=.0009, seed=s())); o = p.lathe('hole', [(f*.99, z0+h*.885), (f*1.0, z0+h*.912), (0, z0+h*.912)], soot, steps=32, seed=s()); B.append(o)
        n = 1; q = u(.0085, .0115)
        for k in range(n): flame_place(2*math.pi*k/n, z0+h*.60, r*.93, q, 0)
        if u(0, 1) < .8: B.append(m.handle('grip', (-r*.78, 0, h*.84), (-r*.90, 0, h*.30), r*.55, clay, r=.0050, up=r*.12, seed=s()))
        for k in range(R.randint(0, 3)): zr = z0+h*(.70+.055*k); rr = r*(.955-.075*k)  ; B.append(m.ring('line', [Vector((rr*math.cos(t), rr*math.sin(t), zr)) for t in [2*math.pi*j/72 for j in range(72)]], .0011, clay, sides=6))
    return p.join(B, 'x'), dict(kind=kind, tone=tone)
