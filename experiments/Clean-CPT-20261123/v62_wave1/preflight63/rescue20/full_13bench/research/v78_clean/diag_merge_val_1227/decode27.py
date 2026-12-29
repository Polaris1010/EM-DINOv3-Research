from base import *
j,k,c,d=sys.argv[1:];j,c,d=map(int,(j,c,d))
base=(c,d)==configs[0]
assert j in [0,1] and k in allkeys and (base or k in V and (c,d) in configs)
dst=tag(j,k,c,d)
assert not dst.exists()
src=(env('o')/'score.py').read_text().split('model,key=sys.argv')[0].replace('from audit import *','').replace('from revised_sources import check','')
exec(src)
B,C,D=probs(j,k)
gt,ok,spacing=loadgt(k)
assert gt.shape==B.shape==C.shape==D.shape==ok.shape
K=math.ceil(15e6/np.prod(spacing));valid=int(ok.sum());contact=set()
print(time.ctime(),k,j,c,d,gt.shape,K)
mask=(B>.85)&(C<c/100)&(D>d/100)
seeds,n=nd.label(mask,np.ones((3,3,3)),output=np.int32)
del mask
pre=plain(graph(gt,ok,seeds)) if base else {}
drop(seeds,20)
after=np.count_nonzero(np.bincount(seeds.ravel())[1:])
post=plain(graph(gt,ok,seeds)) if base else {}
print(time.ctime(),'markers',n,after)
pred=cc3d.connected_components(bounded_bcd(D,seeds,B>.5),connectivity=6,out_dtype=np.uint32) if after else np.zeros(gt.shape,np.uint32)
del seeds
print(time.ctime(),'watershed')
rows=[]
for vol in (['V0','V15'] if k in V else ['V15']):
 if vol=='V15':drop(pred,K)
 stats,hit,p,_,_=score(pred)
 if base:
  old=next(x for x in json.load((folder(j,k)/'BCD.json').open()) if x['volume']==vol)
  for m in ['TP','FP','FN','PQ','Dice','mSA']:assert abs(old[m]-stats[m])<1e-7,(m,old[m],stats[m])
 rows.append(dict(case=k,model=['P0','C0'][j],C=c/100,D=d/100,volume=vol,K=K,raw=n,kept=int(after),**{m:stats[m] for m in 'PQ Dice SQ RQ mSA TP FP FN merge split'.split()}))
 print(time.ctime(),vol,stats['PQ'])
mapping={}
if base:
 s=VolumeScore()
 for z in range(len(gt)):s.add(gt[z],pred[z],ok[z])
 for (a,b),v in s.overlaps.items():
  if v*2>=s.gt[a]:mapping.setdefault(int(a),[]).append(int(b))
put(dst,dict(rows=rows,hit={int(i):int(t[0])for i,t in hit.items()},mapping=mapping,pre=pre,post=post))
