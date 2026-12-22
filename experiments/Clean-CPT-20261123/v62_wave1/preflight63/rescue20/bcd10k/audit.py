from pathlib import Path
import numpy as np,json,hashlib,sys
r=Path(__file__).resolve().parent
def load(p,n):
    a=[]
    with p.open() as f:
        for line in f:
            if not line.endswith('\n'):break
            a.append(json.loads(line))
            if len(a)==n:break
    return a
def check(n=200,gate=False):
    digests=set()
    prev=load(r.parent/'N0cos29_10k/trace.jsonl',n)
    for name in ('N0_BCD_10k','P0_FG1_BCD_10k','N2_FG0_BCD_10k','FG1_BCD_10k'):
        path=r/name/'trace.jsonl'
        if not path.exists():
            print(name,'missing')
            if gate:raise RuntimeError(name)
            continue
        rows=load(path,n)
        if gate: assert len(rows)==n
        if not rows: continue
        assert all(t['update']==t['actual']==i and t['precision']=='bf16' and t['scale'] is None for i,t in enumerate(rows,1))
        h=hashlib.sha256(''.join(t['data_sha']+str(t['source'])+str(t['target']) for t in rows).encode()).hexdigest()
        digests.add(h)
        x=np.asarray([[t[k] for k in ('L_B','L_C','L_D','loss','global_preclip','peak_reserved_GiB','peak_allocated_GiB')] for t in rows])
        assert np.isfinite(x).all()
        orig=sum(t['data_sha']==p['data_sha'] for t,p in zip(rows,prev))
        print(name,len(rows),'old_match',orig,'sha',h[:16],'mean',np.round(x.mean(0)[:4],6),'last',np.round(x[-1,:4],6),'peak',np.round(x.max(0)[4:],4),'s',round(rows[-1]['seconds'],2),flush=True)
    if gate:assert len(digests)==1,'sampling mismatch'
if __name__=='__main__':check(int(sys.argv[1]),'--gate' in sys.argv)
