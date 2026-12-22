import json,hashlib,math,statistics as st
from pathlib import Path
from itertools import islice
R=Path(__file__).resolve().parent
names=['N0_BCD_ME2CEM_10k','P0_FG1_BCD_ME2CEM_10k','CleanC0_FG1_BCD_ME2CEM_10k','N2_FG0_BCD_ME2CEM_10k']
def verify(limit):
    seq=[]
    info={}
    for name in names:
        f=R/name/'trace.jsonl'
        if not f.exists():return False
        with f.open() as h:rows=[json.loads(l) for l in islice(h,limit) if l.endswith('\n')]
        if len(rows)!=limit:return False
        keys=['L_B','L_C','L_D','loss','global_preclip']
        for i,x in enumerate(rows,1):
            assert x['update']==x['actual']==i and x['precision']=='bf16' and x['scale'] is None
            assert x['domain']==('cem' if i%4==0 else 'me2') and all(math.isfinite(x[k]) for k in keys)
            assert len(x['target'])==5 and len(x['source'])==2
        seq.append([[x['data_sha'],x['target'],x['source'],x['domain'],x['lr']] for x in rows])
        info[name]={'peak_GiB':max(x['peak_reserved_GiB'] for x in rows),'elapsed':rows[-1]['seconds']}
        for domain in ('me2','cem'):
            selected=[x for x in rows if x['domain']==domain]
            info[name][domain]=dict(steps=len(selected),**{k:st.mean(x[k] for x in selected) for k in keys})
    assert seq[0]==seq[1]==seq[2]==seq[3]
    result=dict(steps=limit,sequence_sha256=hashlib.sha256(json.dumps(seq[0]).encode()).hexdigest(),skips=0,models=info)
    path=R/f'verified_four_{limit}.json'
    if not path.exists():
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(result,indent=2));tmp.replace(path)
    print('PASS',limit,result['sequence_sha256'],flush=True)
    return True
if __name__=='__main__':
    import sys
    print(verify(int(sys.argv[1])))
