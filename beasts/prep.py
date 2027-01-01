"""prep.py FIGURE ORDER-JSON: what one try changes in a figure's own files, on the machine that builds it. head: another head sheet; wide: shoulders moved out by so many dots of the body sheet."""
import json, os, shutil, sys
me, o = sys.argv[1], json.loads(sys.argv[2]); src = me+'/source/'
if o.get('head'):
    shutil.copy(src+f"head-{o['head']}.png", src+'head.png')
    if os.path.exists(src+'head-normal.png'): os.remove(src+'head-normal.png')   # the twin belongs to the other head
if o.get('arm') is not None:
    p = me+'/character.json'; c = json.load(open(p)); c['joints'] = [{'joint': 'upperarm', 'turn': [0, -8, o['arm']]}]; json.dump(c, open(p, 'w'))
if o.get('arms'):
    p = me+'/brief.json'; b = json.load(open(p)); b['arms'] = o['arms']; json.dump(b, open(p, 'w'), indent=2)
if o.get('wide'):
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
                v = step(82*k, 104*k, y)*(1-step(165*k, 225*k, y)); d = o['wide']*k*share*v
                if d < .05: continue
                to = x + np.sign(x)*d*step(26*k, 62*k, np.abs(x)) + mid; back = np.interp(np.arange(w), to, np.arange(w))
                for c in range(3): out[y0+y, x0:x0+w, c] = np.interp(back, np.arange(w), part[y, :, c])
        Image.fromarray(out.round().astype(np.uint8)).save(src+n+'.png')
