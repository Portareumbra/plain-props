"""sheet.py <results folder> <out folder> : one numbered contact sheet and times.json from the folders p-*. A version that did not come gets a grey tile."""
import sys, os, json, glob, shutil
from PIL import Image, ImageDraw, ImageFont
R, O = sys.argv[1], sys.argv[2]; os.makedirs(O+'/pics', exist_ok=True)
run = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'run.txt'))); final = run['round'] == 'final'
def font(s): return ImageFont.load_default(size=s)
times = []; have = {}; infos = {}
for d in sorted(glob.glob(R+'/p-*')):
    name = os.path.basename(d)[2:]
    for f in glob.glob(d+'/*'):
        b = os.path.basename(f)
        if b.startswith('r_') or b.endswith('.png'): shutil.copy(f, f'{O}/pics/{name}_{b}'); have[(name, b[2:-4])] = f
        elif '.glb' in b: shutil.copy(f, O+'/'+b)
        elif b == 'info.json': i = json.load(open(f)); i['machine'] = name; i['start_after_push_s'] = i['job_start']-run['pushed']; i['draw_after_push_s'] = i.get('draw_start', 0)-run['pushed']; times.append(i)
        elif b == 'log.txt': shutil.copy(f, f'{O}/failed_{name}.txt')
json.dump(times, open(O+'/times.json', 'w'), indent=1)
W, H = 306, 408; cols = 3; rows = []
if final:
    win = run['versions'][0]['n']; cells = [(f'{k[1]}', f) for k, f in sorted(have.items()) if k[0].startswith('shot') or k[0] == f'v{win}']
    cells += [(f'No {k[0][1:]} {k[1]}', f) for k, f in sorted(have.items()) if k[0].startswith('v') and k[0] != f'v{win}']
    cols = 5; W, H = 372, 496; n = max(1, len(cells)); S = Image.new('RGB', (cols*W, ((n+cols-1)//cols)*H), (40, 40, 40)); D = ImageDraw.Draw(S)
    for i, (label, f) in enumerate(cells):
        x, y = i % cols*W, i//cols*H; S.paste(Image.open(f).convert('RGB').resize((W, H), Image.LANCZOS), (x, y)); D.rectangle([x, y, x+8+11*len(label), y+26], fill=(0, 0, 0)); D.text((x+5, y+2), label, fill=(255, 255, 255), font=font(20))
else:
    vs = run['versions']; S = Image.new('RGB', (cols*(2*W+8), ((len(vs)+cols-1)//cols)*(H+34)), (40, 40, 40)); D = ImageDraw.Draw(S)
    for i, v in enumerate(vs):
        n = v['n']; x, y = i % cols*(2*W+8), i//cols*(H+34)
        for j, view in enumerate(('whole', 'near')):
            f = have.get((f'v{n}', view))
            if f: S.paste(Image.open(f).convert('RGB').resize((W, H), Image.LANCZOS), (x+j*W, y+34))
            else: D.rectangle([x+j*W, y+34, x+(j+1)*W-2, y+34+H], fill=(90, 90, 90)); D.text((x+j*W+90, y+230), 'did not come', fill=(255, 255, 255), font=font(18))
        D.text((x+6, y+2), str(n), fill=(255, 220, 90), font=font(28))
        D.text((x+50, y+9), f"{v['form']} {v['tint']}  age {v['age']:.2f} dmg {v['damage']:.2f} oil {v['oil']:.2f} salt {v['salt']:.2f} rope {v['scuff']:.2f}  {('sealed', 'broken seal', 'open')[v['seal']]}", fill=(220, 220, 220), font=font(15))
S.save(O+'/sheet.jpg', quality=90); print('SHEET', S.size, len(have), 'pictures', len(times), 'machines')
