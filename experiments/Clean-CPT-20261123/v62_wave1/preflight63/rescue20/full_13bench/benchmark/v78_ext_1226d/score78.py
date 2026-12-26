from data78 import *
from collections import Counter
model,key=sys.argv[1:]
assert model in models and (key in keys or key==ts.pyra)
root=path(model,key)
assert (root/'READY').is_file()
src=(Path(os.environ['o'])/'score.py').read_text().split('model,key=sys.argv')[0].replace('from audit import *','').replace('from revised_sources import check','')
exec(src)
gt=mb78.load78(key,False) if key in mb78.M else ts.load24(key,'instances')
ok=None if key in mb78.M else ts.load24(key,'mask')
ok=np.ones(gt.shape,bool) if ok is None else ok>0
valid=int(ok.sum());contact=set()
sp=mb78.sp78[key] if key in mb78.M else ts.spacing(key)
K=math.ceil(15e6/np.prod(sp))
if model=='APG':
 pred=np.load(root/'ids.npy',mmap_mode='c')
else:
 B,C,D=[np.load(root/f'{i}.npy',mmap_mode='r') for i in range(3)]
 seeds,n=nd.label((B>.85)&(C<.5)&(D>.25),np.ones((3,3,3)),output=np.int32)
 drop(seeds,20)
 pred=cc3d.connected_components(bounded_bcd(D,seeds,B>.5),connectivity=6,out_dtype=np.uint32) if seeds.max() else np.zeros(gt.shape,np.uint32)
 del seeds
assert pred.shape==gt.shape==ok.shape
rows=[]
for vol in ('V0','V15'):
 if vol=='V15':drop(pred,K)
 a,_,p,_,_=score(pred)
 if key not in mb78.M:assert a['GT']==int(ts.case[key]['valid_instances'])
 for j in ['contactFN','isolatedFN','contactGT']:a.pop(j)
 rows.append(dict(model=model,case=key,volume=vol,instances=len(p),K=K,**a))
 print(vol,a['PQ'],a['mSA'])
save(root/'BCD.json',rows)
(root/'SCORED').touch()
