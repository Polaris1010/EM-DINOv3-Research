"""Collect only complete runs. Output CSV stream to a new file."""
import csv,json,sys,statistics
from pathlib import Path
d=Path(__file__).resolve().parent
w=csv.writer(sys.stdout)
cases=list(csv.DictReader((d/'split_audit.csv').open()))
signature=None
for model in ['P0','Clean-C0_100k','Clean-C1_100k']:
    for mode,tag,n in [('attr','e',480//3),('fov','f',3360)]:
        folder=d/f'v62_{mode}_{model}_{tag}'
        record=json.loads((folder/'DONE.json').read_text())
        data=list(csv.DictReader((folder/('paired.csv' if mode=='fov' else 'scores.csv')).open()))
        assert len(data)==n and all(x['model']==model for x in data)
        w.writerow(['resource',folder.name,n,record['seconds'],record.get('peak_gib',record.get('peak'))])
        if mode=='attr': continue
        keys=[(x['volume'],x['z'],x['y'],x['x'],x['input_sha'],x['source_side'],x['layer']) for x in data]
        assert len(set(keys))==n and (signature is None or signature==keys)
        signature=keys
        for r in cases:
            for side in (128,192,256,320,384):
                a=[x for x in data if x['volume']==r['volume'] and int(x['source_side'])==side and x['layer']=='23']
                assert len(a)==12
                w.writerow(['fov',model,r['volume'],side,len(a),statistics.mean(float(x['cosine']) for x in a),sum(int(x['reflected']) for x in a)])
for i,n in enumerate([100,1097]):
    p=d/f'vol{i}'
    if not (p/'DONE.json').exists():continue
    scores=list(csv.DictReader((p/'planes.csv').open()))
    assert len(scores)==2*n
    for j,r in enumerate(csv.DictReader((p/'volume.csv').open())):
        rows=[x for x in scores if int(x['arm'])==j]
        assert sorted(int(x['z']) for x in rows)==list(range(n))
        for k in ['tp','fp','fn','tn']:
            assert sum(int(x[k]) for x in rows)==int(r[k.upper()])
        w.writerow(['ttt',*r.values()])
    w.writerow(['time',i,*json.loads((p/'DONE.json').read_text()).values()])
