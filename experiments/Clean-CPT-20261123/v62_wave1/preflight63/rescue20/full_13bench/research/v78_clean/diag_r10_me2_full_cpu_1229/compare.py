from aggregate import *
def additional():
 # Additional paired diagnostics only from already materialized matches
 import pickle
 hist=defaultdict(set);nSeen=Counter()
 with open(Path(os.environ['b'])/'attribution/bcd_stages.csv') as fh:
  for r in csv.DictReader(fh):
   if r['case'] in V and r['model'] in models and r['view']=='V0':
    key=(r['model'],r['case']);nSeen[key]+=1
    if r['tp'] in ['1','True','1.0']:hist[key].add(int(r['id']))
 def matchsets(m,k):
  u=trace[m,k]
  with (S/'records'/(m+'_'+k+'.pkl')).open('rb') as f:z=pickle.load(f)
  g=z['graph'];f=z['features'];n=f['size']
  p={v:set(scores[m,k,v]['IDs']) for v in paths}
  assert u['K']>=64
  if u['D']['stages']['V0_partition_same']:p['V0']=p['D64']
  else:
   assert nSeen[m,k]==len(u['ids'])
   p['V0']=hist[m,k]
  p['B1']=p['D64'];p['B2']=p['M64']
  p['V15']=set(count(g,n>=u['K']))
  p['B3']=set(count(g,conf2(f,u['K'])))
  p['C2b']=set(count(g,(n>0)&~((n<u['K'])&(f['bsum']<.8*n))))
  for q,ids in p.items():
   assert len(ids)==scores[m,k,q]['TP'] and len(ids.intersection(u['smallIDs']))==scores[m,k,q]['smallTP']
  return p
 def conf2(f,k):
  n=f['size']
  return (n>0)&~((n<k)&(f['bsum']<.75*n)&(f['dmax']<.35))
 def record(m,k,v,l,w):
  a,b=match[m][v],match[l][w]
  sm=set(trace[m,k]['smallIDs']);gt=set(trace[m,k]['ids'])
  r=dict(model=m,case=k,after=v,other=l,before=w)
  for key,ids in [('Kept',a&b),('Lost',b-a),('Gained',a-b),('Neither',gt-(a|b))]:
   r[key]=len(ids);r[key+'_ID']='|'.join(map(str,sorted(ids)))
   r['small_'+key]=len(ids&sm)
  out.append(r)
 out=[]
 for k in V:
  match={m:matchsets(m,k) for m in models}
  for m,v,w in itertools.product(models,paths,['V0','V15','B1','B2','B3','C2b']):record(m,k,v,m,w)
  for i,l,v in itertools.product(['-15','-16'],['H','PIB'],paths):
   record('IB'+i,k,v,l+i,v)
 table(X/'anchor_GT_IDs.csv',out)
if __name__=='__main__':
 collect();summary();transitions();effects();additional()
 print('aggregation complete')
