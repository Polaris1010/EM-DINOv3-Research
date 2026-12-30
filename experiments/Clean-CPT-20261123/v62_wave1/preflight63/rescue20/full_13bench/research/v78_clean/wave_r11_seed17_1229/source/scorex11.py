from base8 import *
import gc,traceback
while not (Y/'status/B_ready').exists():time.sleep(90)
from xdata import *
import cc3d,resource
assert not os.getenv('CUDA_VISIBLE_DEVICES')
src=(O/'score.py').read_text().split('model,key=sys.argv')[0].replace('from audit import *','').replace('from revised_sources import check','')
exec(src)
prior=[f'{a}-{i}' for a in ['IB','H','PIB','HN','ZIB'] for i in [15,16]]
def base(m):
 return Path(os.environ['b' if m.startswith('H-') else 'w'])/'external'
def calc(m,k,p):
 global gt,ok,valid,contact
 new=m in jobs
 r=read(p/'READY')
 assert k in keys and r['model']==m and r['case']==k
 if new:assert r['checkpoint']==good(m) and r['protocol']==sha(ext/'manifest.json')
 else:
  old=read(base(m)/'score'/f'{m}_{k}.json')
  assert all(q['case']==k and q['model']==m and q['checkpoint']==r['checkpoint'] for q in old)
 if k in mbdata.M:
  gt=mbdata.load78(k,False);ok=np.ones(gt.shape,bool);sp=mbdata.sp78[k]
 else:
  gt=ts.load24(k,'instances');mask=ts.load24(k,'mask')
  ok=mask>0 if mask is not None else np.ones(gt.shape,bool)
  sp=ts.spacing(k)
 contact=set();valid=int(ok.sum());K=math.ceil(15e6/np.prod(sp))
 b,c,d=[np.load(p/f'{n}.npy',mmap_mode='r') for n in range(3)]
 assert b.shape==c.shape==d.shape==gt.shape==ok.shape and all(np.isfinite(q).all() for q in (b,c,d))
 sig=[stamp(t) for t in (b,c,d)]
 if 'bcd' in r:assert r['bcd']==sig
 else:assert m.startswith('H-') and not new
 seeds,n=nd.label((b>.85)&(c<.50)&(d>.25),np.ones((3,3,3)),output=np.int32)
 drop(seeds,20);seeds[b<=.50]=0
 if not new and 'marker' in old[0]:assert old[0]['marker']==stamp(seeds)
 water=bounded_bcd(d,seeds,b>.50) if seeds.max() else np.zeros(gt.shape,np.uint32)
 del seeds,c,d
 def cc():return cc3d.connected_components(water,connectivity=6,out_dtype=np.uint32)
 rows=[]
 def collect(pred,v):
  t,_,pp,_,_=score(pred)
  for x in ['contactGT','contactFN','isolatedFN']:t.pop(x)
  if k not in mbdata.M:assert int(ts.case[k]['valid_instances'])==t['GT']
  rows.append(dict(model=m,case=k,checkpoint=r['checkpoint'],view=v,K=K,pred=len(pp),recall=t['TP']/t['GT'],**t))
 a=cc()
 if new:
  collect(a,'V0');drop(a,K);collect(a,'V15')
 else:
  if 'pre_filter' in old[0]:assert stamp(a)==old[0]['pre_filter']
  else:
   base0=next(x for x in old if x['view']=='V0')
   got=score(a)[0]
   assert all(abs(float(got[q])-float(base0[q]))<1e-9 for q in ['PQ','Dice','mSA','TP','FP','FN'])
   dump(ext/'status'/('verified_'+m+k),dict(sha=sig))
 del a
 drop(water,64)
 a=cc();del water
 v=np.zeros(int(a.max())+1,'i8');s=np.zeros(len(v))
 for sl,bb in zip(a,b):
  v+=np.bincount(sl.ravel(),minlength=len(v))
  s+=np.bincount(sl.ravel(),weights=bb.ravel(),minlength=len(v))
 kill=(v<K)&(s<.8*v)
 for sl in a:sl[kill[sl]]=0
 collect(a,'C2b')
 dump(scored(m,k),rows)
 del gt,ok
while not (Y/'STOP_QUEUE').exists():
 pending=0
 for m,k in itertools.product(jobs+prior,keys):
  flag=ext/'status'/('missing_'+m+k)
  if scored(m,k).exists() or flag.exists():continue
  pending+=1
  d=work(m,k) if m in jobs else base(m)/'cache'/(m+'_'+k)
  if not all((d/n).exists() for n in ['READY','0.npy','1.npy','2.npy']):
   if m in prior and reserve('absent_'+m+k):dump(flag,dict(model=m,case=k,reason='archived probabilities absent; no re-inference'))
   continue
  if mem()<(300 if k=='salivary_gland' else 185):continue
  if not reserve('score_'+m+k):continue
  try:calc(m,k,d);print(time.ctime(),m,k,'OK')
  except Exception:
   dump(ext/'status'/('fail_score_'+m+k),dict(error=traceback.format_exc()))
   traceback.print_exc()
  gc.collect();break
 else:
  if not pending:break
  time.sleep(50)
