"""Read receipts after all paired runs. Never edits the experiment directories."""
import hashlib,json,math,sys
from pathlib import Path
root=Path(__file__).resolve().parent
def audit(tag):
    rows=[]
    reference=None
    for i in range(4):
        arm=f'N{i}'
        d=root/f'v62_{arm}_{tag}'
        r=json.loads((d/'DONE.json').read_text())
        steps=json.loads((d/'steps.json').read_text())
        assert r['arm']==arm and r['updates']==len(steps)==200
        assert [x['update'] for x in steps]==list(range(1,201))
        assert all(math.isfinite(x['loss']) for x in steps)
        assert math.isfinite(r['val']) and r['last']==steps[-1]
        fingerprints=[s['data_sha'] for s in steps]
        assert hashlib.sha256(''.join(fingerprints).encode()).hexdigest()==r['sequence']
        sig=r['cnn'],fingerprints
        if reference is None: reference=sig
        assert sig==reference,arm
        if i:
            assert all(math.isfinite(v) for x in steps for v in [x['proj_grad'],x['proj_change'],*x['gates']])
            assert steps[-1]['proj_change']>0 and math.isfinite(r['impact'][0]) and r['impact'][0]>0
        rows.append(r)
    print(json.dumps(rows,allow_nan=False))
if __name__=='__main__':audit(sys.argv[1])
