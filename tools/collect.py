"""collect.py - puts the pieces of one run together: python tools/collect.py <folder with all artifacts> <out>     Needs Pillow.
Keeps the pieces that passed (and are not on the strike list), draws <family>.jpg with all of them and <family>_near.jpg with the pictures from 1 m, writes <family>.json."""
import sys, os, json, glob, shutil
from PIL import Image, ImageDraw
src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); E = {}
for f in sorted(glob.glob(src+'/**/report_*.json', recursive=True)):
    try: L = json.load(open(f, encoding='utf8'))
    except ValueError as x: print('BROKEN REPORT', f, x); continue
    for e in L: e['dir'] = os.path.dirname(f); E.setdefault(e['name'].rsplit('_', 1)[0], []).append(e)
for fam, L in E.items():
    L.sort(key=lambda e: e['seed']); F = json.load(open(f'families/{fam}/family.json', encoding='utf8'))
    for kind, px, cols in (('whole', 300, 8), ('near', 480, 5)):
        S = Image.new('RGB', (cols*px, -(-len(L)//cols)*px), (90, 90, 90)); d = ImageDraw.Draw(S)
        for i, e in enumerate(L):
            f = f'{e["dir"]}/{e["name"]}_{kind}.jpg'; x, y = i % cols*px, i//cols*px
            if os.path.exists(f): S.paste(Image.open(f).resize((px, px)), (x, y))
            d.text((x+6, y+5), f'{e["seed"]} {e["result"]} {e.get("triangles", 0)//1000}k', fill=(20, 20, 20) if e['result'] == 'PASS' else (230, 0, 0))
        S.save(f'{out}/{fam}{"" if kind == "whole" else "_near"}.jpg', quality=85)
    good = [e for e in L if e['result'] == 'PASS' and e['seed'] not in F['strike']]; os.makedirs(f'{out}/{fam}', exist_ok=True)
    for e in good:
        for t in ('.glb', '_light.glb'): shutil.copy(f'{e["dir"]}/{e["name"]}{t}', f'{out}/{fam}/')
    for e in L: del e['dir']
    json.dump(dict(family=fam, kept=len(good), made=len(L), pieces=L), open(f'{out}/{fam}.json', 'w', encoding='utf8'), indent=1); print(fam, len(good), 'of', len(L), 'kept')
