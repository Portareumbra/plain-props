"""plan.py - turns an order into jobs for the workflow. Reads families/order.txt, or FAMILIES, FIRST, COUNT when the workflow was started by hand. Prints matrix=<json>."""
import os, re, json, sys
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = dict(families='all', first='0', count='2')
for l in open(os.path.join(R, 'families', 'order.txt'), encoding='utf8'):
    m = re.fullmatch(r'(families|first|count)=([a-z0-9,]+)', l.strip())
    if m: O[m[1]] = m[2]
    elif l.strip() and not l.startswith('#'): sys.exit('order.txt: this line is not understood: '+l.strip())
if os.environ.get('GITHUB_EVENT_NAME') == 'workflow_dispatch': O = {k: os.environ.get(k.upper()) or v for k, v in O.items()}
have = sorted(d for d in os.listdir(os.path.join(R, 'families')) if os.path.isfile(os.path.join(R, 'families', d, 'build.py')))
fam = have if O['families'] == 'all' else O['families'].split(',')
if set(fam)-set(have): sys.exit('no such family: '+repr(sorted(set(fam)-set(have))))
first, count = int(O['first']), int(O['count'])
if not (0 <= first <= 9999 and 1 <= count <= 60): sys.exit('first 0 to 9999, count 1 to 60')
if len(fam)*count > 300: sys.exit('300 pieces in one run at most, this order is '+str(len(fam)*count))
print('matrix='+json.dumps({'include': [dict(family=f, first=a, count=min(10, first+count-a)) for f in fam for a in range(first, first+count, 10)]}))
