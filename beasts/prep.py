"""prep.py FIGURE ORDER-JSON: what one try changes in a figure's own files, on the machine that builds it. head: another head sheet; wide: shoulders moved out by so many dots of the body sheet."""
import json, os, shutil, sys
me, o = sys.argv[1], json.loads(sys.argv[2]); src = me+'/source/'
if o.get('four'):   # four legs are built under out/beast, the job collects from out/figure
    n = os.path.basename(me); os.makedirs('out/figure', exist_ok=True); os.makedirs('out/beast/'+n, exist_ok=True); os.symlink(os.path.abspath('out/beast/'+n), 'out/figure/'+n)
if o.get('head'):
    shutil.copy(src+f"head-{o['head']}.png", src+'head.png')
    if os.path.exists(src+'head-normal.png'): os.remove(src+'head-normal.png')   # the twin belongs to the other head
if o.get('arm') is not None or o.get('curl') is not None:
    p = me+'/character.json'; c = json.load(open(p))
    if o.get('arm') is not None: c['joints'] = [{'joint': 'upperarm', 'turn': [0, -8, o['arm']]}]
    if o.get('curl') is not None: c['curl'] = o['curl']
    json.dump(c, open(p, 'w'))
if o.get('arms'):
    p = me+'/brief.json'; b = json.load(open(p)); b['arms'] = o['arms']; json.dump(b, open(p, 'w'), indent=2)
if o.get('wide') or o.get('thick') or o.get('stance'):
    import numpy as np
    from PIL import Image
    def step(a, b, x): t = np.clip((x-a)/(b-a), 0, 1); return t*t*(3-2*t)
    for n in ('body', 'body-normal'):
        a = np.asarray(Image.open(src+n+'.png').convert('RGB')).astype(float); H, W, _ = a.shape; out = a.copy()
        k = W/1774; cw, ch = W/4, H/2; xs = np.arange(W)
        for cell in range(8):
            x0, y0 = int(round(cell % 4*cw)), int(round(cell//4*ch)); w = int(cw); h = int(ch)
            share = np.cos(np.radians(45*cell))**2     # a side view shows no width
            if share < .01: continue
            part = a[y0:y0+h, x0:x0+w]
            blue = np.abs(part - part[2, 2]).sum(2) > 40
            feet = blue[int(370*k):int(415*k)].any(0).nonzero()[0]; mid = (feet[0]+feet[-1])/2
            x = np.arange(w)-mid
            for y in range(h):
                v = step(82*k, 104*k, y)*(1-step(165*k, 225*k, y)); d = o.get('wide', 0)*k*share*v
                if d < .05: continue
                to = x + np.sign(x)*d*step(26*k, 62*k, np.abs(x)) + mid; back = np.interp(np.arange(w), to, np.arange(w))
                for c in range(3): out[y0+y, x0:x0+w, c] = np.interp(back, np.arange(w), part[y, :, c])
            # thicker arms: stretched up and down about their own middle line. Legs set wider: moved apart below the knees' upper end.
            arm_y = 129*k
            for i in range(w):
                far = step(62*k, 88*k, abs(i-mid)); f = 1+(o.get('thick', 1)-1)*far
                if f > 1.001:
                    col = out[y0:y0+h, x0+i].copy(); r = np.arange(h)-arm_y; a1, a2 = 30*k, 75*k
                    to = arm_y+np.sign(r)*np.interp(np.abs(r), [0, a1, a2, h], [0, a1*f, a2, h])
                    back = np.interp(np.arange(h), to, np.arange(h))
                    for c in range(3): out[y0:y0+h, x0+i, c] = np.interp(back, np.arange(h), col[:, c])
            if o.get('stance'):
                for y in range(int(230*k), h):
                    d = o['stance']*k*share*step(230*k, 300*k, y)
                    if d < .05: continue
                    row = out[y0+y, x0:x0+w].copy(); to = x + np.sign(x)*d*step(0, 14*k, np.abs(x)) + mid; back = np.interp(np.arange(w), to, np.arange(w))
                    for c in range(3): out[y0+y, x0:x0+w, c] = np.interp(back, np.arange(w), row[:, c])
        Image.fromarray(out.round().astype(np.uint8)).save(src+n+'.png')
