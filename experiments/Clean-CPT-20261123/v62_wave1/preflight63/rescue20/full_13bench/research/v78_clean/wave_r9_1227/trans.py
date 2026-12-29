from factor import *
from collections import Counter
A=Y/'attribution'
shape={(x['case'],x['id']):x for x in rows(A/'morphology.csv')}
pairs=[('C4-15','M4-15')]+[(a+'-'+s,a+'M-'+s) for s in ('15','16') for a in ('H','PH')]
cols='tp match deleted failure graph cluster block BC BCD dBCmax dBCmargin raw filtered kept other best nOverlap'.split()
def build(K,M):
 allr=[]
 for v,k in itertools.product(vs,V):
  def load(m):return {t['id']:t for t in rows(A/f'{m}_{k}_{v}.csv')}
  l=load(K);r=load(M)
  assert l.keys()==r.keys() and len(l)==sum(c==k for c,_ in shape)
  for i,x in l.items():
   y=r[i];z=shape[k,i]
   assert z['n']==x['n']==y['n']
   state={'10':'Lost','11':'Kept','01':'Gained','00':'Neither'}[x['tp']+y['tp']]
   fail=y if state=='Lost' else x if state=='Gained' else None
   t=dict(**z,version='v24576012',K=K,M=M,view=v,state=state,err=fail['failure'] if fail else '',first=fail['block'] if fail else '',failedCluster=k+'_'+fail['cluster'] if fail else '',contactGroup='contact' if int(z['neighbors']) else 'isolated',size='small' if int(z['small']) else 'other')
   for a,o in [('K',x),('M',y)]:t.update({a+'_'+c:o[c] for c in cols})
   allr.append(t)
 return allr
def marks(rr):
 ct=Counter(x['state'] for x in rr);n=len(rr)
 k=ct['Kept']+ct['Lost'];m=ct['Kept']+ct['Gained']
 assert n==sum(ct.values()) and m-k==ct['Gained']-ct['Lost']
 assert k==sum(int(x['K_tp']) for x in rr) and m==sum(int(x['M_tp']) for x in rr)
 return dict(n=n,**{x:ct[x] for x in ['Kept','Lost','Gained','Neither']},netLoss=k-m,TPK=k,TPM=m,delta=(m-k)/n if n else None,lossRisk=ct['Lost']/k if k else None,gainRisk=ct['Gained']/(n-k) if n>k else None)
def summarize(rr,prefix):
 tab=[];breaks=[];qrows=[];eg=[];rate=[]
 for K,M in pairs:
  if not any(x['K']==K for x in rr):continue
  for v in vs:
   s=[x for x in rr if x['K']==K and x['view']==v]
   assert len(s)==len(shape)
   supported={x['source'] for x in s if int(x['small'])}
   for size in ('small','other','all'):
    u=[x for x in s if size=='all' or size==x['size']]
    g=dict(K=K,M=M,view=v,size=size)
    for key,ls in [('all',u),('common',[x for x in u if x['source'] in supported])]+[(k,[x for x in u if x['case']==k]) for k in V]:
     for dim,names in [('all',['all']),('complete',['0','1']),('contactGroup',['contact','isolated'])]:
      for label in names:
       a=[x for x in ls if dim=='all' or x[dim]==label]
       tab.append(dict(**g,scope=key,dimension=dim,value=label,**marks(a)))
    for src in ['pooled']+s0:
     t=[x for x in u if src=='pooled' or x['source']==src]
     for tag in ['first','err']:
      for q in sorted({x[tag] for x in t if x[tag]}):
       l=[x for x in t if x[tag]==q]
       breaks.append(dict(**g,source=src,tag=tag,category=q,**marks(l),lostClusters=len({x['failedCluster'] for x in l if x['state']=='Lost'}),gainClusters=len({x['failedCluster'] for x in l if x['state']=='Gained'})))
    for state in ('Lost','Gained','Kept','Neither'):
     t=[x for x in u if x['state']==state]
     for cut in ('all','1','0'):
      a=[x for x in t if cut=='all' or x['complete']==cut]
      for f in 'vol peak surface_volume zLayers zSpan LM LS contact neighbors XY Z physical contactGap norm contactNorm K_dBCmax M_dBCmax'.split():
       z=[float(x[f]) for x in a if x[f]!='']
       qrows.append(dict(**g,state=state,complete=cut,feature=f,n=len(z),total=len(a),q=np.quantile(z,[.25,.5,.75]).tolist() if z else None))
     for graph in ['many','other']:
      cand=[x for x in t if (x['err']=='many')==(graph=='many')]
      if cand:eg.append(min(cand,key=lambda x:(x['case'],int(x['id']))))
   bins=dict(peak=[46.945,90,150],LS=[2,4,8],contact=[1e-12,.1,.3],zLayers=[5,10,20],vol=[7.5e6,15e6,30e6],surface_volume=[.025,.05,.1],physical=[5,15,30])
   for f,cut in bins.items():
    groups=defaultdict(list)
    for x in s:
     j=int(np.searchsorted(cut,float(x[f]),side='right')) if x[f] else -1
     for t in [('pooled','all','all'),(x['source'],x['size'],x['complete'])]:groups[t+(j,)].append(x)
    for (src,size,c) in sorted(set(t[:3] for t in groups)):
     for j in range(-1,len(cut)+1):
      l=groups[src,size,c,j]
      rate.append(dict(K=K,M=M,view=v,source=src,size=size,complete=c,feature=f,breaks=cut,bin=j,lowN=len(l)<10,**marks(l)))
   for size in ['all','small','other']:
    l=[x for x in s if x['size']==size or size=='all']
    for common in (False,True):
     a=[x for x in l if not common or x['source'] in supported]
     m={k:marks([x for x in a if x['case']==k]) for k in V if any(x['case']==k for x in a)}
     x,y=[agg({k:t[z]/t['n'] for k,t in m.items()}) for z in ('TPK','TPM')]
     assert abs(y-x-agg({k:t['delta'] for k,t in m.items()}))<1e-9
     tab.append(dict(K=K,M=M,view=v,size=size,scope='macro_common' if common else 'macro_full',dimension='source',value='all',n=len(set(map(group,m))),recK=x,recM=y,delta=y-x))
     if v=='V0' and size=='small' and not common:print(K,round(x,6),round(y,6),marks(l),flush=True)
 for f,t in [('gt_transitions',rr),('size_effects',tab),('error_clusters',breaks),('morphology_quartiles',qrows),('strata',rate),('examples',eg)]:table(A/(prefix+f+'.csv'),t)
if __name__=='__main__':
 total=[]
 for i,(K,M) in enumerate(pairs):
  while not all(scorefile(m,k).is_file() for m in (K,M) for k in V):timewait(90)
  total+=build(K,M)
  if not i:summarize(total,'R8_')
 summarize(total,'')
 table(A/'bcd_stages.csv',[x for m,k,v in itertools.product(models+['C4-15','M4-15'],V,vs) for x in rows(A/f'{m}_{k}_{v}.csv')])
