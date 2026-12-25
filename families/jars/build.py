"""Plain clay jars: six kinds of vessel, thrown, chipped, filled. make(seed) -> one object, foot at z 0."""
import math, random
import parts as p, more as m
CLAY = {'red': (.42, .17, .085), 'pale': (.56, .44, .29), 'brown': (.27, .15, .085), 'grey': (.22, .20, .18)}

def make(seed):
    R = random.Random(seed*7919+11); kind = ('amphora', 'storage', 'waterjar', 'jug', 'cookpot', 'bowl', 'storage', 'amphora')[seed % 8]
    c = R.choice(('red', 'red', 'pale', 'brown', 'grey') if kind != 'cookpot' else ('brown', 'grey', 'red')); clay = p.material('clay_'+c, tuple(x*R.uniform(.88, 1.1) for x in CLAY[c]), .85)
    u = R.uniform; B = []; bands = []; wall = .009; chips = R.choice((0, 0, 1, 2, 3)); lean = u(-.03, .03)
    if kind == 'storage':
        H = u(.62, 1.02); w = H*u(.29, .36); f = w*u(.42, .55); n = w*u(.55, .72); wall = .016
        L = [(f, 0), (f*1.03, H*.03), (w*.78, H*.24), (w, H*u(.50, .62)), (w*.90, H*.80), (n, H*.915), (n*.99, H*.95), (n*1.16, H*.985), (n*1.15, H)]
    elif kind == 'amphora':
        H = u(.62, .92); w = H*u(.185, .235); n = w*u(.34, .42); wall = .010
        L = [(w*.16, 0), (w*.20, H*.05), (w*.42, H*.14), (w*.86, H*.36), (w, H*u(.52, .58)), (w*.80, H*.70), (n*1.05, H*.79), (n*.95, H*.90), (n*1.25, H*.955), (n*1.32, H)]
    elif kind == 'waterjar':
        H = u(.40, .54); w = H*u(.33, .38); n = w*u(.36, .44); f = w*.52
        L = [(f, 0), (f*1.04, H*.03), (f*.92, H*.055), (w*.86, H*.33), (w, H*u(.52, .58)), (w*.76, H*.72), (n, H*.81), (n*.98, H*.90), (n*1.5, H*.975), (n*1.55, H)]
    elif kind == 'jug':
        H = u(.20, .34); w = H*u(.29, .36); n = w*u(.42, .56); f = w*.60; wall = .006
        L = [(f, 0), (f*1.05, H*.035), (w*.93, H*.25), (w, H*u(.38, .46)), (w*.76, H*.62), (n, H*.76), (n*1.02, H*.88), (n*1.36, H*.98), (n*1.4, H)]
    elif kind == 'cookpot':
        H = u(.17, .27); w = H*u(.50, .60); n = w*u(.66, .78); wall = .006
        L = [(w*.35, 0), (w*.62, H*.05), (w*.94, H*.28), (w, H*.48), (w*.86, H*.74), (n, H*.86), (n*1.04, H*.93), (n*1.18, H*.985), (n*1.2, H)]
    else:
        H = u(.10, .20); w = H*u(.85, 1.15); f = w*.42; wall = .007
        L = [(f, 0), (f*1.02, H*.08), (f*.86, H*.13), (w*.66, H*.34), (w*.90, H*.62), (w*.97, H*.85), (w*1.05, H*.97), (w*1.06, H)]
    line = m.smooth(L, 9 if H > .5 else 7)
    def at(z):
        for (r0, z0), (r1, z1) in zip(line, line[1:]):
            if z0 <= z <= z1: return r0+(r1-r0)*(z-z0)/max(1e-6, z1-z0)
        return line[-1][0]
    if kind == 'cookpot': bands = [(0, H*u(.30, .5), p.material('soot', (.022, .02, .019), .95))]
    steps = 72 if H < .3 else 96
    body = m.pot('body', line, wall, clay, bands, steps, ridge=u(.0004, .0011)*(1 if H > .3 else .6), oval=u(.003, .014), lean=lean, seed=seed, chips=chips, floor=max(.02, H*.06) if kind != 'amphora' else H*.10); B.append(body)
    sw = u(0, 360); mid = wall*.5
    def ear(a, za, zb, out, r, flat=.55, up=0.0): 
        ra, rb = at(za)-mid, at(zb)-mid; B.append(m.handle('ear', (ra*math.cos(a)+lean*za*za, ra*math.sin(a), za), (rb*math.cos(a)+lean*zb*zb, rb*math.sin(a), zb), out, clay, r, flat, seed=seed+len(B), up=up))
    def lug(a, z, w2, out, r):
        q = []; ra = at(z)-mid
        for s in (-1, 1): e = a+s*w2/max(ra, .01); q.append((ra*math.cos(e)+lean*z*z, ra*math.sin(e), z))
        B.append(m.handle('lug', q[0], q[1], out, clay, r, .8, seed=seed+len(B), up=out*.35))
    if kind == 'amphora':
        for s in (0, math.pi): ear(s, H*.70, H*.925, H*.045, .013)
    if kind == 'storage':
        for s in range(R.choice((2, 4))): lug(s*math.pi*(1 if s < 2 else 1)+(math.pi/2 if s > 1 else 0), H*.80, .055, .045, .014)
        if u(0, 1) < .7:       # a cord of clay with finger marks, or two
            for z in ((H*.70,), (H*.36, H*.72))[R.randint(0, 1)]:
                n = 120; B.append(m.ring('band', [((at(z)+.003+.0035*math.cos(k*2*math.pi*24/n))*math.cos(2*math.pi*k/n)+lean*z*z, (at(z)+.003+.0035*math.cos(k*2*math.pi*24/n))*math.sin(2*math.pi*k/n), z+.001*math.sin(k*.7)) for k in range(n)], .0105, clay, 8))
    if kind == 'waterjar':
        for s in (0, math.pi): lug(s, H*.55, .045, .038, .010)
        ear(math.pi/2, H*.66, H*.93, H*.07, .011)
    if kind == 'jug': ear(math.pi/2, H*.42, H*.95, H*u(.10, .17), .0085, up=H*.03)
    if kind == 'cookpot':
        for s in ((0, math.pi) if u(0, 1) < .6 else (0,)): ear(s, H*.55, H*.93, H*.12, .008)
    if kind == 'bowl' and u(0, 1) < .6:
        for s in (0, math.pi): lug(s, H*.80, .03, .028, .007)
    # what is in it
    what = R.choice({'storage': ('grain', 'olives', 'oil', 'lid', 'empty'), 'amphora': ('lid', 'lid', 'empty'), 'waterjar': ('empty', 'oil'), 'jug': ('empty', 'wine'), 'cookpot': ('lid', 'empty', 'olives'), 'bowl': ('olives', 'grain', 'wine', 'empty')}[kind])
    zf = H*(.86 if kind != 'bowl' else .72); rf = at(zf)-wall*.5; ox = lean*zf*zf
    def rin(z): return min(rf, at(z)-wall*.6)
    def fill(name, col, rough, dome, wob): B.append(p.place(p.lathe('fill', [(rin(zf-.02), zf-.02), (rin(zf-.004), zf-.004), (rf, zf)]+[(rf*math.cos(k*math.pi/20), zf+dome*math.sin(k*math.pi/20)) for k in range(1, 10)]+[(0, zf+dome)] if dome else [(rin(zf-.02), zf-.02), (rf, zf), (0, zf+.0002)], p.material(name, col, rough), steps=48, wobble=wob, seed=seed), (ox, 0, 0)))
    if what == 'oil': fill('oil', (.30, .24, .03), .08, 0, 0)
    if what == 'wine': fill('wine', (.10, .008, .015), .1, 0, 0)
    if what == 'grain': fill('grain', (.58, .40, .15), .95, rf*.28, .003)
    if what == 'olives':
        mat = [p.material('olive', (.10, .11, .03), .35)]; count = min(90, max(14, int((rf/.0125)**2*.62)))
        def one(i, a, t): k = .95+.12*m.n1(i*1.1, seed); return p.place(p.lathe('o', [(0, -.0125*k), (.0062, -.0095*k), (.0088, 0), (.0062, .0095*k), (0, .0125*k)], mat[0], steps=9), a, t)
        for o in m.pile(rf, zf-.012, rf*.25, .010, count, one, mat[0], rin(zf-.042)): B.append(p.place(o, (ox, 0, 0)))
    if what == 'lid':
        r = line[-1][0]; oz = lean*H*H
        if kind == 'amphora':  # a stopper of wood under a cloth of pitch, with cord
            w0 = p.material('wood_lid', (.30, .19, .10), .85); B.append(p.place(p.lathe('stop', [(r*.60, H-.05), (r*.80, H-.012), (r*.86, H+.012), (r*.80, H+.024), (0, H+.027)], w0, steps=36, wobble=.0015, seed=seed), (oz, 0, 0)))
            B.append(m.ring('cord', [((at(H*.90)+.0035)*math.cos(k*math.pi/36)+lean*(H*.9)**2, (at(H*.90)+.0035)*math.sin(k*math.pi/36), H*.90+.002*math.sin(k*.9)) for k in range(72)], .0045, p.material('cord', (.42, .32, .18), .95)))
        else:
            z = H+wall*.2; B.append(p.place(p.lathe('lid', m.smooth([(r*.985, z), (r*1.03, z+.008), (r*.80, z+.022), (r*.25, z+.036), (r*.11, z+.045), (r*.15, z+.062), (r*.10, z+.070)], 5)+[(0, z+.0705)], clay if kind == 'cookpot' or u(0, 1) < .5 else p.material('wood_lid', (.30, .19, .10), .85), steps=56, wobble=.001, seed=seed), (oz, 0, 0)))
    o = p.join(B, 'x'); return o, dict(kind=kind, clay=c, content=what, chips=chips)
