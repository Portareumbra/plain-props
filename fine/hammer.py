"""A smith's hammer, lying: forged head with a flat face and a narrow peen, ash handle, iron wedge."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, nail, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench
WOOD, FOOT = 'wood_planks', 0
ANVIL = 'anvil' in AGE.get('looks', ())          # hammer_anvil = what the hammer strikes on
if ANVIL: FOOT, BARK, CAGE, AGE['barkoff'], AGE['metal'] = .05, True, .014, .55, ((.100, .092, .088), (.105, .045, .020), (.22, .21, .19), (.46, .44, .40))
Z = .017
def life():
    L = Life(31); R = L.R
    L.rub([(.17, 0, Z), (.31, 0, Z)], .030, 1.0).add(DARK, lambda w, n: .45*np.clip((w[:, 0]-.13)/.05, 0, 1)*np.clip(.6+noise(w, 30, 3), 0, 1))                                   # 1
    L.add(WEAR, lambda w, n: np.clip((-w[:, 1]-.052)/.006, 0, 1)*np.clip(.75+.5*noise(w, 120, 4), 0, 1)).add(WEAR, lambda w, n: .8*np.clip((w[:, 1]-.050)/.008, 0, 1)*np.clip(.5+noise(w, 120, 5), 0, 1))     # 2
    for _ in range(9): L.knock((R.uniform(-.014, .014), -.060, Z+R.uniform(-.014, .014)), R.uniform(.002, .005), R.uniform(.0004, .0012))
    for _ in range(12): L.knock((R.uniform(.022, .055), R.choice([-1, 1])*.012, Z+R.uniform(-.01, .01)), R.uniform(.003, .007), R.uniform(.0006, .002))                             # 3
    return L.add(GRIME, lambda w, n: .5*np.clip(1-(w[:, 0]-.017)/.03, 0, 1)*(w[:, 0] > .012)*np.clip(.6+noise(w, 50, 6), 0, 1))
def parts():
    if ANVIL: return anvil()
    B = Bench(31, life()); sq = lambda th, t: (1-.22*np.abs(np.sin(th))**2)*(1+.10*np.exp(-((t-.93)/.07)**2)-.10*np.exp(-((t-.30)/.16)**2))
    h = B.pole((-.022, 0, Z), (.325, 0, Z), .0135, .0150, .0015, 0, around=24, segs=24, tone=(.80, .04), edge=.004); s0 = h.shape; h.shape = lambda th, t: s0(th, t)*sq(th, t)
    w = lambda t: np.interp(t, [0, .10, .18, .36, .50, .64, .80, 1], [.031, .032, .027, .029, .034, .030, .031, .033]); k = lambda t: np.interp(t, [0, .10, .18, .36, .50, .64, .80, 1], [.031, .032, .027, .030, .033, .028, .017, .005])
    B.iron([(0, -.062, Z), (0, .062, Z)], (1, 0, 0), w, k, segs=40, edge=.0045, cross=6); B.iron([(-.0232, 0, Z-.009), (-.0232, 0, Z+.009)], (0, 1, 0), .003, .003, segs=2)
    for q in B.P[:1]: pass
    return B.P

def anvil():
    """a squat forged anvil block set into an oak stump with its bark, held by a band of two twisted irons; scorched wood round the block"""
    R = np.random.default_rng(151); u = lambda a, b: float(R.uniform(a, b)); H, r = .46, .195; top = H+.118; L = Life(151)
    L.ground(.06, .9)
    face = lambda w, n: (w[:, 2] > top-.012)*np.clip(n[:, 2]*2-.8, 0, 1)
    L.add(POLISH, lambda w, n: face(w, n)*np.clip(1.1-np.hypot(w[:, 0]/.11, w[:, 1]/.065)**2*.75+.25*noise(w, 60, 1), 0, 1))
    for _ in range(38): L.knock((u(-.09, .09), u(-.05, .05), top), u(.004, .012), u(.0005, .0017))
    for _ in range(14): L.knock((u(-.125, .125), float(R.choice([-1, 1]))*.072, top), u(.007, .016), u(.0012, .0030))
    L.add(DARK, lambda w, n: .95*np.clip(1.25-np.hypot(w[:, 0]/.24, w[:, 1]/.20)+.45*noise(w, 22, 2), 0, 1)*(w[:, 2] > H-.07)*(w[:, 2] < H+.012))       # scorched wood round the block
    L.add(DARK, lambda w, n: .65*np.clip(noise(w, 11, 3)*1.8-.1, 0, 1)*(w[:, 2] < H-.05))
    L.add(WEAR, lambda w, n: .7*np.clip(noise(w, 35, 4)*2-.9, 0, 1)*(w[:, 2] > H-.012)*(w[:, 2] < H+.01))
    for a, l in ((.5, .24), (2.4, .15), (4.5, .30)):                                                                        # the stump splits from the top
        d = np.array([math.cos(a), math.sin(a), 0]); L.split(d*r*1.04+(0, 0, H-.004), d*r*1.04+(.006, .004, H-l), .0038, .022, d); L.split(d*r*1.05+(0, 0, H), d*r*.62+(0, 0, H), .0028, .012, (0, 0, 1))
    for _ in range(26): a = u(0, 6.3); m = np.array([math.cos(a), math.sin(a), 0])*u(.13, .17)+(0, 0, H); d = np.array([math.cos(a+u(-.8, .8)), math.sin(a+u(-.8, .8)), 0]); L.scratch(m-d*.018, m+d*.018, u(.001, .002), u(.002, .005), (0, 0, 1))
    side = lambda th, t: np.clip((.985-t)*60, 0, 1)*np.clip(1.6-2.4*np.exp(-((th+1.5)/.22)**2-((t-.30)/.17)**2), 0, 1)
    P = [Part('cyl', (H, r), at((0, 0, 1), (1, 0, 0), (0, 1, 0), (0, 0, H/2)), 1510, wood=WOOD, tone=(.80, .28), life=L, bark=side, shape=lambda th, t: 1+.035*np.cos(2*th+.9)+.028*np.cos(3*th+1)+.012*np.cos(7*th)+.020*np.abs(np.sin(6.5*th+1.3*np.sin(t*5)))+.009*np.sin(13*th+t*9)+.17*np.clip(1-t*3.2, 0, 1)**2*(.75+.5*np.cos(4*th+2)), edge=.008, around=48, segs=9, rings=5, dents=14, rough=1.3)]
    def block(p):
        o = p.copy(); z = p[:, 2]/.165+.5; waist = 1-.20*np.exp(-((z-.34)/.22)**2); o[:, 0] *= waist; o[:, 1] *= waist
        o[:, 2] += .0025*np.clip(1-(p[:, 0]/.145)**2, 0, 1)*np.clip(1-(p[:, 1]/.08)**2, 0, 1)*(p[:, 2] > .05)                    # a crowned face
        return o+np.stack([.0045*noise(p, 22, 61), .0045*noise(p, 22, 62), .0030*noise(p, 30, 63)], 1)
    P.append(Part('box', (.285, .158, .165), at((1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, top-.086)), 1511, mat='iron', tone=(1, .35), life=L, form=block, edge=.0065, segs=22, cross=12, cracks=0, dents=0))
    P[-1].lines = {2: np.linspace(-.072, .072, 13)}
    B = Bench(151, Life(152))                    # the irons have their own wear: the wood's splits do not run through them
    for k in (0, 1):                                                                                                        # two irons laid round each other
        a = np.linspace(3.9, 3.9+2*math.pi*1.002, 220); tw = a*17+k*math.pi; rr = r*(1+.035*np.cos(2*a+.9)+.028*np.cos(3*a+1)+.012*np.cos(7*a))+.0065+.0050*np.cos(tw)
        B.iron(list(np.stack([rr*np.cos(a), rr*np.sin(a), H-.085+.0065*np.sin(tw)], 1)), (0, 0, 1), .0095, .0095, segs=150, edge=.0030, tone=(1, .45))
    e = np.array((math.cos(3.9), math.sin(3.9), 0)); q = e*(r*(1+.035*math.cos(2*3.9+.9)+.028*math.cos(3*3.9+1)+.012*math.cos(7*3.9))+.016)+(0, 0, H-.085)                     # a forged clip over the joint
    B.iron([q+(0, 0, -.019), q+(0, 0, .019)], (-e[1], e[0], 0), .034, .012, segs=4, edge=.003, tone=(1, .4))
    P += B.P
    return P
