"""A plain wooden chest on four corner posts, with a low pitched lid, pegged."""
import math, numpy as np
from fine import AGE, Part, Rope, Life, at, noise, settle, turns, POLISH, GRIME, BLEACH, RAW, DARK, WEAR
from shapes import Bench, Lathe, Strands, soft, weave, braid, handle, up
WOOD, FOOT = 'wood_planks', .06
X, Y, H = .90, .42, .50
def parts():
    l = Life(122); l.rub([(-.12, -Y/2-.03, H), (.12, -Y/2-.03, H)], .05, 1.0, .0006).ground(.09, .8).add(GRIME, lambda w, n: .5*np.clip((w[:, 2]-H-.02)/.04, 0, 1)*np.clip(noise(w, 12, 2)*1.6, 0, 1))
    for _ in range(24): l.knock((l.R.uniform(-X/2, X/2), l.R.choice([-1, 1])*(Y/2+.02), l.R.uniform(.02, H)), l.R.uniform(.006, .014), l.R.uniform(.001, .0025))
    l.drag((-.2, -Y/2-.022, .30), (1, 0, .2), (0, 0, .08), (0, -1, 0), 26, .22, (.0005, .001), (.0002, .0007), .2).ring((.22, .03, H+.07), .055, (0, 0, 1.), .6)
    B = Bench(122, l, WOOD, (.66, .9), (.06, .2)); u = B.u
    for a in (-1, 1):
        for b in (-1, 1): B.board((H, .070, .070), (a*(X/2-.035), b*(Y/2-.035), H/2), (0, 0, 1), (1, 0, 0), segs=12, edge=.006, tone=(u(.55, .72), .1), back=1)
    for b in (-1, 1):
        y = b*(Y/2-.018); 
        for z, h in ((.165, .150), (.320, .150), (.452, .104)):
            B.board((X-.125, h, .026), (0, y, z), (1, 0, 0), (0, 0, 1), segs=18, cross=4, splits=[(-b*(X-.125)/2, u(-.03, .03), -b*(X-.125)/2+b*u(.08, .2), .0014, .009)] if z == .32 else [])
            for a in (-1, 1): B.peg((a*(X/2-.035), b*(Y/2+.0005), z), (0, b, 0), .0085)
    for a in (-1, 1):
        for z, h in ((.165, .150), (.320, .150), (.452, .104)): B.board((Y-.125, h, .026), (a*(X/2-.018), 0, z), (0, 1, 0), (0, 0, 1), segs=10, cross=4)
        B.add(Part('box', (Y-.05, .060, .034), at((0, 1, 0), (0, 0, 1), (1, 0, 0), (a*(X/2-.02), 0, H+.028)), 3000+a, wood=WOOD, life=l, tone=(.7, .1), edge=.004, segs=20, cross=5, form=lambda p: p*np.stack([p[:, 0]*0+1, 1-np.clip(np.abs(p[:, 0])/(Y/2)-.1, 0, 1)*.8, p[:, 0]*0+1], 1)))
    for i in (-1, 0, 1): B.board((X-.13, .115, .024), (0, i*.118, .095), (1, 0, 0), (0, 1, 0), segs=14)
    for b in (-1, 1):
        th = .24; y = np.array((0, b*math.cos(th), -math.sin(th))); B.board((X+.045, .245, .030), (0, b*.118, H+.040), (1, 0, 0), y*b if b > 0 else -y, segs=28, cross=7, dents=18, edge=.005, tone=(u(.72, .9), .08))
    B.board((X+.02, .040, .022), (0, 0, H+.078), (1, 0, 0), (0, 1, 0), segs=12, edge=.008, tone=(.6, .12))
    B.hoop((0, -Y/2+.001, .43), (0, 1, 0), .030, .008, .008, segs=30, tone=(1, .7)); return B.P
