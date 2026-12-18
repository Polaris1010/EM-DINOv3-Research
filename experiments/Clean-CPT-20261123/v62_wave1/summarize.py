from pathlib import Path
from collections import defaultdict
import csv,json,numpy as np
d=Path(__file__).resolve().parent
rows=list(csv.DictReader((d/'split_audit.csv').open()))
roles={x['volume']:x['role'] for x in rows}
tasks=sorted([*d.glob('v62_scale_*_b'),*d.glob('v62_reg_*_c')])
assert len(tasks)==6
reference=None
for task in tasks:
    receipt=json.loads((task/'DONE.json').read_text())
    a=list(csv.DictReader((task/'paired.csv').open()))
    idx={(r['volume'],r['z'],r['y'],r['x'],r['input_sha']) for r in a}
    assert reference is None or reference==idx
    reference=idx
    assert len(a)==len(idx)*4*(15 if 'scale' in task.name else 8)
    print('cost',task.name,len(idx),len(a),receipt['seconds'],receipt['peak_gib'])
    out=defaultdict(list)
    for r in a:
        if r['layer']=='23':
            out[(r['model'],r['arm'],r['pixels'],r['volume'])].append(r)
    for k,entries in out.items():
        gap=[float(x['fg_gap']) for x in entries if x['fg_gap']]
        print('row',*k,roles[k[3]],len(entries),np.mean([float(x['cosine']) for x in entries]),len(gap),np.mean(gap) if gap else 'NA')
