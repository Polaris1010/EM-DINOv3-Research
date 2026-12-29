from record8 import *
from plan import timewait
T8=Y/'training'
def calc(m,end):
 data=[]
 with (path(m)/'trace.jsonl').open() as f:
  for i in range(1,end+1):
   x=json.loads(next(f))
   assert x['actual']==x['update']==i and x['dynamics']['pre_step']==i-1
   if m=='M4-15' and x['domain']=='cem':
    assert x['Dout'] and not any(x['Dout']) and x['L_D']==0
   data.append(x)
 for a,b in ((0,2000),(2000,6000),(6000,10000)):
  if a>=end:break
  ss=data[a:b]
  ds=[x['dynamics'] for x in ss]
  yy=np.array([x['stage'] for x in ds])
  assert np.isfinite(yy).all()
  c=np.array([x['domain']=='cem' for x in ss])
  row=dict(model=m,start=a+1,end=a+len(ss),ME2=int(sum(~c)),CEM=int(sum(c)),peak=max(x['peak_reserved_GiB'] for x in ss),s_per_step=(ss[-1]['seconds']-ss[0]['seconds'])/(len(ss)-1))
  rr=np.array([d['reduce_shared'] for d in ds])
  grads.append(dict(**row,layer='shared_reduce',weight=rr[:,:,0].mean(0).tolist(),grad=rr[:,:,1].mean(0).tolist(),gate=None,g_grad=None,sat_grad=None))
  for j in range(2):
   l,x,r,z,e,u,f=yy[:,j].transpose(2,0,1)
   h=z/np.maximum(x,1e-12)
   v=u/np.maximum(x,1e-12)
   hit=(f<1)&(m!='H-15')
   any8=hit.any(1)
   sat=hit.all(1)
   g=np.abs([d['grad'][j] for d in ds])
   p=np.array([d['out'][j] for d in ds])
   row2=dict(**row,layer='stage'+str(2+j))
   grads.append(dict(**row2,weight=p[:,0].mean(),grad=p[:,1].mean(),gate=np.mean([d['gates'][j] for d in ds]),g_grad=g.mean(),sat_grad=g[sat].mean() if sat.any() else None))
   means=dict(zip('cnnL2 cnnRMS rawL2 rawRMS effL2 effRMS factor'.split(),yy[:,j].mean((0,1))))
   dyn.append(dict(**row2,**means,raw=h.mean(),effective=v.mean(),effMax=v.max(),rawMedian=np.median(h),rawP95=np.quantile(h,.95),rawMax=h.max(),rawL2ratio=np.mean(r/l),effL2ratio=np.mean(e/l),factorMin=f.min(),factorP95=np.quantile(f,.95),sampleHit=hit.mean(),stepHit=any8.mean(),longest=max([len(list(vals)) for val,vals in itertools.groupby(any8) if val]+[0]),ME2hit=any8[~c].mean(),CEMhit=any8[c].mean()))
   counts=defaultdict(list)
   for t,q in zip(ss,hit):
    for s,flag in zip(t['source'] if t['domain']=='me2' else ['cem']*len(q),q):
     counts[s.split('_')[0]].append(flag)
   for s,q in counts.items():sources.append(dict(**row2,domain=s,n=len(q),trigger=np.mean(q)))
pairs=[]
for n,stage in [(200,'200'),(2000,'2k'),(6000,'6k'),(10000,'10k')]:
 while not all((path(m)/f'step{n}.READY').exists() for m in jobs):timewait(60)
 dyn=[];grads=[];sources=[]
 for seed in ('15','16'):
  record=None
  for m in jobs:
   if m.endswith(seed):
    d=read(path(m)/f'paired{n}.json')
    if record is None:record=d
    assert record==d
    pairs.append(dict(model=m,step=n,**d))
    calc(m,n)
 for file,rows in zip(['paired_hashes','fusion_dynamics','gradient_dynamics','source_trigger'],[pairs,dyn,grads,sources]):table(T8/(file+'.csv'),rows)
 add('S2-'+stage,'PASS','same seed pairing and M4 mask',dict(paired=sha(T8/'paired_hashes.csv'),fusion=sha(T8/'fusion_dynamics.csv'),groups=7,step=n),'gate radial cancellation and hidden drift possible','H and P4; same seed labels and crop; separate effective from raw RMS','engineering checks only','compare fixed-window drift and final TP, FP, FN')
 print(n,'PASS',flush=True)
