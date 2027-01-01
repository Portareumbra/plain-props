# maps.py - run by shape.py when a scans folder and a fourth word are given. colour, normal, roughness(G)+metal(B) for oak, end grain, hemp, iron; and the quay of the pictures.
import os, gc; BVS = .55
from PIL import Image; Image.MAX_IMAGE_PIXELS = None; SC = sys.argv[2]+'/'; os.makedirs(OUT+'/tex', exist_ok=True)
def put(name, a): Image.fromarray(np.clip(a[::-1]*255+.5, 0, 255).astype(np.uint8)).save(f'{OUT}/tex/{name}.png', compress_level=1)
def nrm(h, du, dv):
    "h in metres, pixel size in metres; row 0 = v 0"
    gx = (np.roll(h, -1, 1)-np.roll(h, 1, 1))/(2*du); gy = np.gradient(h, axis=0)/dv; l = 1/np.sqrt(gx*gx+gy*gy+1); return np.stack([-gx*l, -gy*l, l], -1).astype(F)*F(.5)+F(.5)
def rd(p): a = np.asarray(Image.open(SC+p)); return a.astype(F)/(65535 if a.dtype != np.uint8 else 255)
C3 = lambda *c: np.array(c, F)/255
def mix(a, c, k): a += (c-a)*k[..., None].astype(F); return a
def one(d): return d[..., 0] if d.ndim == 3 else d
V = U; Z = Z.astype(F); P = P.astype(F); n = TS; du = tau*R0/n; dv = (H-Z0)/n; zz = Z[:, None]; W3 = lambda s, t: wander(s, t).astype(F)
# ---- oak
q = [(85, 147), (482, 537), (153, 219), (421, 475), (226, 280), (349, 413)]; src = rd('wood_planks/diff.jpg'); dsp = one(rd('wood_planks/disp.png')); kpl = src.shape[0]/600
nb = len(q); col = np.zeros((n, n, 3), F); grain = np.zeros((n, n), F); wt = np.zeros((1, n), F)
for b in range(nb):                                    # six planks of the scan stand round the post, grain up, soft overlap
    d = adiff(P, (b+.5)/nb*tau-pi)/tau*nb; J = np.nonzero(np.abs(d) < .56)[0]; y0, y1 = q[b]; xx = (150+b*171)+Z*2780; xx = src.shape[1]-60-xx if b % 2 else xx
    for jj in np.array_split(J, 8):
        yy = (y0+(y1-y0)*(d[jj]/1.12+.5))*kpl; w_ = np.clip((.56-np.abs(d[jj]))/.12, 0, 1)[None].astype(F); gx, gy = np.meshgrid(xx, yy, indexing='ij'); co = [gy, gx % src.shape[1]]
        for c in range(3): col[:, jj, c] += map_coordinates(src[..., c], co, order=1, mode='wrap').astype(F)*w_
        grain[:, jj] += map_coordinates(dsp, co, order=1, mode='wrap').astype(F)*w_; wt[:, jj] += w_
col /= wt[..., None]; grain /= wt; del src, dsp; lum = col.mean(-1); lo = gaussian_filter(lum, .02/dv, mode=('nearest', 'wrap'), truncate=2.5); det = np.clip(lum/(lo+1e-4), .45, 1.5); grain -= gaussian_filter(grain, .01/dv, mode=('nearest', 'wrap'), truncate=2.5); grain /= grain.std()+1e-9; del lum, lo; log('oak: scan laid')
sh = ((.010*grid(21, 7, 5, U, V)+.0035*grid(22, 22, 9, U, V))/du).astype(np.int32); ix = (np.arange(n, dtype=np.int32)[None]+sh) % n; del sh
st_ = .55*grid(23, 2300, 9, U, V); st_ += .5*grid(24, 1000, 6, U, V); st_ += .45*grid(25, 380, 4, U, V); st_ = np.take_along_axis(st_, ix, 1).astype(F); po = grid(26, 2100, 60, U, V); po += .55*grid(27, 420, 9, U, V); po = np.take_along_axis(np.clip((po-.62)*3.2, 0, 1), ix, 1).astype(F); del ix; gc.collect()
waist = waist.astype(F); R = R.astype(F); cav = R-gaussian_filter(R, .006/dv, mode=('nearest', 'wrap'), truncate=2.5); cav = np.clip(cav/F(.0011), -1.5, 1.2); ck = np.clip(crack*1.8, 0, 1).astype(F)
big = (grid(28, 5, 4, U, V)+.5*grid(29, 13, 9, U, V)).astype(F); grey = (np.clip(.60+.32*big+.25*ss(zz, .55, .9)-.1*(P[None] > 1.2), .12, .95)*(1-.75*waist)).astype(F)
ten = col.mean((0, 1)); col *= F(.45)/ten.mean()*C3(118, 92, 70).mean()*np.array([1.06, .98, .88], F); col += .55*C3(118, 84, 54); col *= (det**.9)[..., None]
mix(col, C3(150, 142, 130)*(.55+.45*det)[..., None], grey); col *= (1+.13*st_*(1-.5*waist))[..., None]; col *= (1-.42*po*(1-.5*waist))[..., None]; col *= np.where(cav > 0, 1+.16*cav, 1+.30*cav)[..., None].astype(F); rough = .80+.05*st_-.06*np.clip(cav, 0, 1); hgt = .00013*grain*(1-.7*waist)+.00016*st_*(1-.8*waist)-.00030*po*(1-.7*waist); log('oak: grain')
# the rope's seat: brown, closed, burnished across the grain
bur = (grid(33, 26, 1900, U, V)+.6*grid(34, 60, 800, U, V)).astype(F); mix(col, C3(82, 54, 33)*(.72+.35*det)[..., None], .62*waist*np.clip(.9+.25*big, .3, 1)); col *= (1+.07*bur*waist)[..., None]; rough += waist*(-.30+.06*bur); hgt += F(.00005)*bur*waist; del bur
hand = (np.exp(-((zz-.70)/.05)**2)*(.5+.3*big)*(1-waist)).astype(F); col *= (1-.18*np.clip(hand, 0, 1))[..., None]; rough -= .12*np.clip(hand, 0, 1)
# foot: wet, then the white line of dried salt, then a little bloom above it
edge = .125+.030*grid(35, 6, 2, U, V)[:1]+.010*grid(36, 23, 2, U, V)[:1]+.004*st_; d = (zz-edge).astype(F); wet = ss(-d, -.012, .022); col *= (1-.60*wet)[..., None]; mix(col, C3(38, 40, 26), .22*ss(-d, .02, .09)); rough = rough*(1-wet)+(.40+.06*st_)*wet
spk = (grid(37, 700, 620, U, V)+.7*grid(38, 210, 190, U, V)+.5*grid(39, 60, 40, U, V)).astype(F); salt = np.exp(-(d-.006)**2/(2*.0065**2))*np.clip(.62+.55*spk, 0, 1)+.34*np.exp(-np.clip(d, 0, 1)/.05)*(d > 0)*np.clip(spk*.9+.35*st_-.1, 0, 1)+.5*np.exp(-(d+.047)**2/(2*.003**2))*np.clip(spk, 0, 1); salt = np.clip(salt, 0, .88)*(1-ck); mix(col, C3(206, 202, 190), salt*.85); rough = rough*(1-salt)+.92*salt; hgt += .00022*salt*(.6+.5*spk); del spk, d, edge; log('oak: wet and salt')
# rust that ran down from the iron
ru = (.30*np.exp(-np.clip(ZB-WB/2-zz, 0, 1)/.014)*(zz < ZB)*np.clip(.7+.7*grid(41, 50, 3, U, V), 0, 1)).astype(F)
for p0, z0_ in nails:
    L_ = .05+.10*(abs(math.sin(p0*7))); q_ = np.clip((ZB-WB/2-zz)/L_, 0, 5); ru += (.75*np.exp(-(adiff(P[None], p0+.03*W3(5, Z)[:, None])*R0/(.0055+.006*np.clip(q_, 0, 1)))**2)*np.exp(-q_*1.3)*(zz < ZB-WB/2+.004)*np.clip(.75+.5*st_, 0, 1)).astype(F)
ru = np.clip(ru, 0, .8)*(1-.6*waist); mix(col, C3(104, 52, 24)*(.7+.3*det)[..., None], ru*.8); del ru
# lichen: only low on the sides, where no hand and no rope goes
g = np.random.default_rng(45); ed = (grid(46, 260, 250, U, V)+.8*grid(47, 90, 90, U, V)).astype(F)
for i in range(74):
    cl = [(-.35, .33), (.5, .27), (2.3, .36), (-2.85, .30), (-2.1, .23), (1.5, .40), (-1.25, .36)][g.integers(7)]; p0, z0_ = cl[0]+g.normal(0, .17), cl[1]+g.normal(0, .035); ra = g.gamma(3, .0028)+.0025; i0, i1 = np.searchsorted(Z, [z0_-ra*1.7, z0_+ra*1.7]); jj = np.nonzero(np.abs(adiff(P, p0)) < ra*1.7/R0)[0]; yel = g.random() < .30; gre = g.random() < .7; kk = g.uniform(.85, 1.1)
    if i1-i0 < 2 or len(jj) < 2: continue
    k = np.ix_(range(i0, i1), jj); x_ = adiff(P[jj], p0)[None]*R0; y_ = (Z[i0:i1]-z0_)[:, None]; r_ = np.hypot(x_, y_)/ra; an = np.arctan2(y_, x_); r_ = r_*(1+.13*np.sin(an*5+i)+.10*np.sin(an*11+2*i))+.28*ed[k]; m_ = np.clip((1-r_)*6, 0, 1)*(1-ck[k])*(1-waist[k])*(1-wet[k]); c_ = C3(176, 128, 44) if yel else C3(158, 164, 138) if gre else C3(112, 120, 92); hole = np.clip((.42-r_)*2.5, 0, .55)*(ra > .009)
    col[k] += ((c_*kk*(.80+.30*np.clip(r_, 0, 1)+.22*ed[k])[..., None])-col[k])*(m_*(.93-hole))[..., None]; hgt[k] += m_*(.00035+.0003*ed[k])*(1-hole); rough[k] = np.maximum(rough[k], .9*m_)
col *= (1-.80*ck)[..., None]; rough = np.maximum(rough, .85*ck)
# what the mesh does not carry goes into the normal map
fi = (tz*n-.5); uj = ((th+pi)/tau*n-.5); RM = sample(R, fi[:, None]*np.ones((1, NT)), uj[None]*np.ones((NZ, 1))).astype(F); cu = np.r_[uj, uj[0]+n]; RM = np.concatenate([RM, RM[:, :1]], 1); j = np.clip(np.searchsorted(cu, np.arange(n), side='right')-1, 0, NT-1); f_ = np.clip((np.arange(n)-cu[j])/(cu[j+1]-cu[j]), 0, 1).astype(F); A = RM[:, j]*(1-f_)+RM[:, j+1]*f_; i = np.clip(np.searchsorted(fi, np.arange(n), side='right')-1, 0, NZ-2); f_ = np.clip((np.arange(n)-fi[i])/(fi[i+1]-fi[i]), 0, 1).astype(F)[:, None]; A = A[i]*(1-f_)+A[i+1]*f_; A = R-A; A *= (1-ck)*(zz < H-.02); hgt += np.clip(A, -.0006, .0006); del A, RM
put('oak_c', col); del col, st_, po, det, grain, salt, wet, cav, big, grey, ed, hand, ck; gc.collect(); put('oak_n', nrm(hgt, du, dv)); del hgt; put('oak_r', np.stack([np.ones_like(rough), np.clip(rough, .2, 1), np.zeros_like(rough)], -1)); del rough, R, crack, waist; gc.collect(); log('oak done')
# ---- end grain: the scan of a real cut trunk, without its bark
n = max(2048, TS//2); t = ((np.arange(n)+.5)/n-.5)*HS; x_, y_ = np.meshgrid(t, t); z_, c_, p_ = top(x_, y_); r_ = np.hypot(x_, y_); rim = np.interp((p_+pi) % tau, (th+pi), np.hypot(X[-1], Y[-1]), period=tau); rim = np.maximum(rim, .125); e = np.clip(r_/rim, 0, 1.25)
s_ = rd('TreeEnd002/TreeEnd002_2K-JPG_Color.jpg')[..., :3]; o_ = one(rd('TreeEnd002/TreeEnd002_2K-JPG_Opacity.jpg')) > .5; m = s_.shape[0]
hx, hy = .405*m, .485*m; an = np.linspace(-pi, pi, 361); ro = []                                             # heart of the scan about here; outline by angle
for q_ in an: k = np.arange(0, m, 2); a_, b_ = (hy+k*math.sin(q_)).astype(int), (hx+k*math.cos(q_)).astype(int); ok = (a_ >= 0) & (a_ < m) & (b_ >= 0) & (b_ < m); a_, b_, k = a_[ok], b_[ok], k[ok]; ro.append(k[o_[a_, b_]].max())
ro = gaussian_filter1d(np.array(ro, float), 6, mode='wrap')*.83; rr_ = np.interp(p_, an, ro)*np.minimum(e, 1.0); co = [hy+rr_*np.sin(p_), hx+rr_*np.cos(p_)]; E_ = np.stack([map_coordinates(s_[..., c], co, order=1, mode='nearest') for c in range(3)], -1).astype(F); dx = HS/n
L_ = E_.mean(-1); lo = gaussian_filter(L_, .012/dx); det = np.clip(L_/(lo+1e-3), .5, 1.6); UU = (np.arange(n)+.5)/n; nz = grid(51, 7, 7, UU, UU)+.5*grid(52, 21, 21, UU, UU); fn = grid(53, 420, 420, UU, UU)+.7*grid(54, 160, 160, UU, UU)
ring = gaussian_filter1d(np.random.default_rng(55).normal(0, 1, 900), 1.6); ring /= ring.std(); rp = e*(1+.03*np.sin(2*p_+1)+.018*np.sin(3*p_)+.02*nz)*300+20; rg = np.interp(rp, np.arange(900), ring).astype(F)
E_ = (.50*C3(150, 138, 120)+.50*E_/E_[e < .9].mean(0)*C3(146, 130, 108))*(det**1.25)[..., None]*(1+.085*rg)[..., None]; mix(E_, C3(126, 122, 114)*det[..., None], np.clip(.55+.35*nz, .1, .9)); mix(E_, C3(84, 66, 48), np.clip(.34*np.exp(-(e/.16)**2)+.26*ss(e, .80, 1.0)+.10*nz, 0, .6)); E_ *= (1+.10*fn)[..., None]; pool = np.clip(-(z_-gaussian_filter(z_, .012/dx))/.0010, 0, 1)*(c_ < .05); E_ *= (1-.30*pool)[..., None]; E_ *= (1-.82*np.clip(c_*1.8, 0, 1))[..., None]; halo = gaussian_filter((c_ > .1).astype(F), .0022/dx); E_ *= (1-.28*np.clip(halo*1.6, 0, 1))[..., None]
hg = (.00013*rg+.00005*fn+.00066*(det-1))*(1-np.clip(c_*2, 0, 1)); put('end_c', E_); put('end_n', nrm(hg.astype(F), dx, dx)); ro_ = np.clip(.84+.05*fn-.05*rg-.10*pool, .4, 1); put('end_r', np.stack([np.ones_like(ro_), ro_, np.zeros_like(ro_)], -1)); del E_, s_, o_, co, z_, c_, p_, hg, L_, lo, det, halo, e, r_, rim, nz, fn, rp, rg, pool; gc.collect(); log('end grain done')
# ---- hemp: every metre of every strand has its own place, nothing repeats
W_ = TS; NR = 20; HT = TS; im_c = np.zeros((HT, W_, 3), np.uint8); im_n = np.zeros_like(im_c); im_r = np.zeros_like(im_c); u = (np.arange(W_)+.5)/W_; cz = np.interp(np.arange(0, LT, .01), np.linspace(0, LT, ns), C0[:, 2]); tone = gaussian_filter1d(np.random.default_rng(58).normal(0, 1, 4000), 6); tone /= tone.std()
for r in range(NR):
    a_, b_ = round(r*HT/NR), round((r+1)*HT/NR); hh = b_-a_; v_ = ((np.arange(hh)+.5)/hh-.03)/.94; y = v_*tau; pos = r+u; k = np.floor(pos/LT); s_ = pos-k*LT; al = (y[:, None]+(tau*s_/YL)[None]); fc = np.cos(al); yarn = np.abs(np.cos(y*NY/2))[:, None]; iy = np.floor(y/tau*NY+.5).astype(int) % NY; g = np.random.default_rng(600+r); VV = np.clip(v_, 0, 1)
    ty = gaussian_filter1d(g.normal(0, 1, (NY, 260)), 7, axis=1); ty /= ty.std(); ty = np.stack([np.interp(u*256, np.arange(260), q_) for q_ in ty])[iy].astype(F)
    sl = (v_*NY+.5) % 1; fb = grid(700+r, 90, 300, u, VV)+.9*grid(730+r, 240, 340, u, VV)+.6*grid(760+r, 34, 130, u, VV); roll = (sl*.006*W_).astype(int); fb = np.take_along_axis(fb, (np.arange(W_)[None]+roll[:, None]) % W_, 1)      # fibres turn inside each yarn
    zc_ = np.interp(s_, np.arange(0, LT, .01), cz); tn = np.interp(s_*60+k*1000, np.arange(4000), tone); gr = np.clip(.55+.22*tn, .05, .95)[None]*(.75+.25*fc)
    c = np.ones((hh, W_, 3), F)*C3(168, 138, 92); mix(c, C3(150, 140, 120), np.clip(gr, 0, 1)); c *= (1+.085*ty+.15*fb)[..., None]; c *= (1-.50*(1-yarn)**2.2)[..., None]; c *= (.28+.72*ss(fc, -.25, .55))[..., None]
    low_ = (1-ss(zc_, .02, .05))[None]; spt = grid(800+r, 60, 9, u, VV)+.6*grid(830+r, 260, 30, u, VV); mix(c, C3(88, 76, 58), np.clip(low_*(.40+.35*spt), 0, .75)); drt = np.clip(.18+.4*spt, 0, .5)*(1-low_); mix(c, C3(96, 78, 54), drt*.6); sa = np.clip((spt-.55)*1.4, 0, .5)*ss(fc, .2, .8)*(1-low_*.5); mix(c, C3(196, 190, 174), sa*.7)
    hg = .00011*fb*yarn**.5; n_ = nrm(hg, 1/W_, tau*rs/(hh*.94)); ro_ = np.clip(.82+.07*fb-.06*fc, .5, 1)
    im_c[a_:b_] = np.clip(c*255, 0, 255); im_n[a_:b_] = np.clip(n_*255, 0, 255); im_r[a_:b_, :, 0] = 255; im_r[a_:b_, :, 1] = ro_*255
for q_, a_ in (('c', im_c), ('n', im_n), ('r', im_r)): Image.fromarray(a_[::-1]).save(f'{OUT}/tex/hemp_{q_}.png', compress_level=1)
del im_c, im_n, im_r; gc.collect(); log('hemp done')
# ---- iron
W_, HT = 4096, 1024; U_ = (np.arange(W_)+.5)/W_; V_ = (np.arange(HT)+.5)/HT; s_ = rd('rusty_metal_02/diff.jpg'); d_ = one(rd('rusty_metal_02/disp.png')); m = s_.shape[0]; yy, xx = np.meshgrid((np.arange(HT)*1.3+300) % m, (np.arange(W_)*.49) % m, indexing='ij'); S_ = np.stack([map_coordinates(s_[..., c], [yy, xx], order=1, mode='wrap') for c in range(3)], -1).astype(F); D_ = map_coordinates(d_, [yy, xx], order=1, mode='wrap').astype(F); D_ = (D_-D_.mean())/D_.std()
ma = np.clip((S_[..., 0]-S_[..., 2])*2.0, 0, 1); nz = grid(91, 18, 5, U_, V_)+.6*grid(92, 70, 18, U_, V_); fn = grid(93, 900, 230, U_, V_)+.7*grid(94, 330, 84, U_, V_); ru = np.clip(.50+.45*ma+.38*nz+.10*fn, 0, 1); c = np.ones((HT, W_, 3), F)*C3(58, 54, 51); c *= (1+.12*fn)[..., None]; mix(c, C3(88, 53, 34)*(1+.20*fn+.12*D_)[..., None], ss(ru, .30, .62)); mix(c, C3(134, 74, 36)*(1+.22*fn)[..., None], ss(ru+.12*fn, .74, 1.02)*.85); mix(c, C3(40, 30, 26), np.clip(.25*grid(95, 40, 14, U_, V_)+.1*fn, 0, .5))
l = (V_-.02)/BVS*.128; fe = np.maximum(np.exp(-((l-.001)/.0022)**2), np.exp(-((l-WB-.0005)/.0022)**2))*(V_ < .6); rb_ = np.clip(fe[:, None]*(.55+.5*nz+.2*fn), 0, 1)
for i in range(7): rb_ = np.maximum(rb_, np.clip(1.15-np.hypot((U_[None]-(i+.5)/7)/.0105, (V_[:, None]-.80)/.082)*1.7, 0, 1)*np.clip(.55+.5*nz+.3*fn, 0, 1))
mix(c, C3(104, 98, 92), rb_*.75); sal = np.clip(grid(97, 500, 120, U_, V_)*.8+nz*.5-.55, 0, .5); mix(c, C3(176, 168, 154), sal*.5); me = np.clip(1-ss(ru, .28, .6)+rb_*.9, 0, 1)*.85; ro_ = np.clip(.80-.34*me+.06*fn+.1*sal, .3, 1); pit = np.clip(grid(98, 420, 110, U_, V_)-.35, 0, 1); hg = .00007*D_*(1-rb_*.7)+.00006*fn*(1-rb_)-.00045*pit*(1-.5*rb_); put('iron_c', c); put('iron_n', nrm(hg.astype(F), .99/W_, .2327/HT)); put('iron_r', np.stack([np.ones_like(ro_), ro_, me], -1)); log('iron done')
# ---- quay slabs, pictures only: 2.4 m of it
n = 3072; U_ = (np.arange(n)+.5)/n; s_ = np.asarray(Image.open(SC+'rock_boulder_dry/diff.jpg').convert('L').resize((n, n), 1), F)/255; d_ = np.asarray(Image.open(SC+'rock_boulder_dry/disp.png')).astype(F); d_ = np.asarray(Image.fromarray(one(d_)/d_.max()).resize((n, n), 1)); d_ = (d_-gaussian_filter(d_, 30, mode='wrap')); d_ /= d_.std(); de = np.clip(s_/(gaussian_filter(s_, 60, mode='wrap')+.01), .5, 1.5); wb = .004*grid(99, 9, 9, U_, U_)+.0016*grid(100, 60, 60, U_, U_); ry = U_[:, None]*3+.13+wb*3; rw = np.floor(ry).astype(int) % 3; rx = U_[None]*2+rw*.37+.28+wb*2; bx = np.floor(rx).astype(int) % 2; jo = np.minimum(np.minimum(ry % 1, 1-ry % 1)*.8, np.minimum(rx % 1, 1-rx % 1)*1.2); j_ = np.clip(1-jo/.006, 0, 1); tn = np.random.default_rng(3).normal(0, .05, (3, 2))[rw, bx]; nz = grid(101, 6, 6, U_, U_)+.5*grid(102, 19, 19, U_, U_)
c = C3(172, 160, 140)*((.45+.55*de)*(1+tn+.09*nz))[..., None]; c = c*(1-.62*j_[..., None]); put('quay_c', c); put('quay_n', nrm((.0005*d_-.006*np.clip(1-jo/.011, 0, 1)**1.5).astype(F), 2.4/n, 2.4/n)); log('quay done')
