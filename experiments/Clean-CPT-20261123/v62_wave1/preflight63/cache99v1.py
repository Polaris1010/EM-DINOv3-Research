from tables29 import *
import cal27 as metric
import pickle
from pathlib import Path
out=a/'speed99'
out.mkdir(exist_ok=True)
lock=read(cal/'lock.json')
assert (lock['fg'],lock['seed'],lock['nm3'])==(.6,.95,15000000)
metric.grid=[0,lock['nm3']]
detail=[];p=[];verified=0;errors=[]
for m in legacy:
    d={}
    for k in sorted(mb|set(me)|{py}):
        metric.name=m;metric.key=k
        path=r/'extra23/volumes'/(m+'_'+k)
        meta=read(path/'done.json')
        assert meta['volume']==k and meta['model']==m
        if k==py:assert meta['spacing']==[30,8,8] and meta['n']==500
        with (path/'stats.pkl').open('rb') as f:s,c=pickle.load(f)
        v=math.prod(meta['spacing'])
        raw,z=list(metric.scan(s,c,v))
        for y in (raw,z):
            y.update(n=meta['n'],MAE=abs(y['FP']-y['FN']),IoU3D=y['Dice3D']/(2-y['Dice3D']))
        def check(u,b,method):
            for j in k3:
                if abs(float(u[j])-float(b[j]))>1e-10:errors.append([m,k,method,j,u[j],b[j]])
        check(raw,mk3(meta),'original')
        t=a/'volumes'/(m+'_'+k)/'done.json'
        if t.exists():
            check(z,mk3(read(t)),'locked')
            verified+=1
        z.update(spacing_zyx_nm=meta['spacing'],also_reinferred=int(t.exists()))
        d[k]=z;detail.append(z)
    p+=pools(m,'3D',d)
    print('model',m,len(d),flush=True)
print('verified',verified,'errors',len(errors),errors[:6],flush=True)
assert verified>=48 and len(detail)==153 and not errors
save(out/'cached_3d_by_volume.csv',detail)
save(out/'cached_3d_scopes.csv',p)
write(out/'verified.json',json.dumps(dict(original_checked=len(detail),locked_checked=verified,lock=lock,errors=errors)))
print('DONE 3D ONLY')
