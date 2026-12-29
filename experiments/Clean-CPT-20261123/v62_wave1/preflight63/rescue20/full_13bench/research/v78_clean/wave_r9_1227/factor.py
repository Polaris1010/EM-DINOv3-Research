from base8 import *
from plan import timewait
L=Y/'validation';F9=Y/'factorial'
models=['H-15']+jobs
vs=['V0','V15']
s0=sorted({k.split('_')[0] for k in V})
capref=['C4-15','M4-15','P4-15','C4-16','P4-16']
refs=['origN','origP','orig15','orig16']+capref
def rows(p):return list(csv.DictReader(p.open()))
def group(k):return k.split('_')[0]
def agg(d,n=8):
 if n==11:return np.mean(list(d.values())) if d else None
 v=[np.mean([x for k,x in d.items() if group(k)==s]) for s in set(map(group,d))]
 return np.mean(v) if v else None
def cont(a,b,c,d):
 return dict(CPT_K=a-b,CPT_M=c-d,Mask_C=c-a,Mask_P=d-b,backbone=((a-b)+(c-d))/2,Mask=((c-a)+(d-b))/2,I=(c-a)-(d-b))
def export():
 dat={};registry=[]
 for m,k in itertools.product(models+refs,V):
  p=scorefile(m,k) if m in models else E/'score'/scorefile(m,k).name
  a=read(p)
  assert len(a)==2 and a[0]['marker']==a[1]['marker']
  for x in a:
   assert x['case']==k and x['model']==m and x['TP']+x['FN']==x['GT']
   dat[m,k,x['volume']]=x
  if m not in models:continue
  base=Y if m!='H-15' else E
  q=read(base/'cache'/f'{m}_{k}'/'ready')
  cp=read(base/'validation'/f'{m}_10000.json')['hash']
  registry.append(dict(model=m,case=k,seed=meta(m)['seed'],checkpoint=cp,score=sha(p),marker=a[0]['marker'],views=2,key=q['key'],status='reused' if base==E else 'new',protocol=sha(Y/'protocol.json'),**(read(Y/'status'/f'{m}.launch') if base==Y else {'host':'97','gpu':1,'pid':'R8'})))
 assert len({x['key'] for x in registry})==88
 table(Y/'registry.csv',registry)
 table(L/'per_case.csv',[dat[m,k,v] for m,k,v in itertools.product(models,V,vs)])

 keys='PQ mSA Dice recall small shared bgFP merge split clusters strongMerge miss zero TP FP FN pred GT SQ RQ pq_no_bg contactFN isolated multi deletedTP deletedFP gpu_sec peak sec'.split()
 for n in (8,11):
  rr=[]
  for m,v in itertools.product(refs+models,vs):
   t=dict(model=m,view=v,n=n)
   for a in keys:
    d={k:dat[m,k,v][a] for k in V if dat[m,k,v][a]!=None}
    t[a]=agg(d,n)
    if len(d)<11:t[a+'N']=len(set(map(group,d))) if n==8 else len(d)
    if a in 'TP FP FN pred bgFP merge split clusters GT'.split():t[a+'Total']=sum(d.values())
    if t[a]!=None:
     r=sum(z/(sum(group(j)==group(k) for j in d) if n==8 else 1) for k,z in d.items())/(len(set(map(group,d))) if n==8 else len(d))
     assert abs(t[a]-r)<1e-7
   rr.append(t)
  table(L/f'macro{n}.csv',rr)
 effects=[];check=[];loo=[]
 for v,key in itertools.product(vs,keys[:12]+['pq_no_bg','FP']):
  src=defaultdict(dict)
  for seed in ('15','16'):
   for k in V:
    def get(a):return dat[a+'-'+seed,k,v][key]
    a,b,c,d=[get(z) for z in ['H','PH','HM','PHM']]
    if None in (a,b,c,d):continue
    t=cont(a,b,c,d);err=t['I']-((c-d)-(a-b))
    assert abs(err)<1e-9
    check.append(dict(seed=seed,case=k,view=v,metric=key,error=err))
    t.update(H=a,PH=b,HM=c,PHM=d)
    x,y=get('C4'),get('P4')
    if x!=None and y!=None:
     t.update(H_C4=a-x,PH_P4=b-y,CPT_interface=a-b-(x-y))
     if seed=='15' and get('M4')!=None:t.update(mask_interface=c-a-(get('M4')-x))
    src[seed][k]=t
  src['avg']={k:{f:(x[f]+src['16'][k][f])/2 for f in x if f in src['16'][k]} for k,x in src['15'].items() if k in src['16']}
  for seed,r in src.items():
   for f in set().union(*[set(x) for x in r.values()]):
    z={k:x[f] for k,x in r.items() if f in x}
    t={s:agg({k:a for k,a in z.items() if group(k)==s}) for s in set(map(group,z))}
    h=dict(seed=seed,view=v,metric=key,effect=f,ncase=len(z),nsource=len(t))
    for s,a in t.items():
     if len(t)>1:loo.append(dict(**h,removed=s,delta=(sum(t.values())-a)/(len(t)-1)))
    effects.append(dict(**h,macro8=agg(z),macro11=agg(z,11),pos=sum(a>0 for a in t.values()),tie=sum(a==0 for a in t.values()),neg=sum(a<0 for a in t.values()),**t,**z))
 table(F9/'effects.csv',effects)
 table(F9/'interaction_check.csv',check)
 table(F9/'leave_one_out.csv',loo)
 print('PASS',len(registry),len(check))
if __name__=='__main__':
 while not all(scorefile(m,k).exists() for m in models for k in V):timewait(120)
 export()
