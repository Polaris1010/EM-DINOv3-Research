import csv,json,collections,itertools
from pathlib import Path
from collections import Counter,defaultdict
w=Path(__file__).parent;v=w.parent
def save(k,rows):
 with (w/k).open('x') as f:
  wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(j for r in rows for j in r)));wr.writeheader();wr.writerows(rows)
def load(p):return json.loads(p.read_text())
scores=[];phi=[];states=[];trans=[]
for k in ['jiang25_vol2','muller21_high_c1']:
 z={}
 for n in range(4):
  x=[load(w/f'{k}_{n}_T{b}.json') for b in ['00','10','01','11']]
  scores+=x
  a,b,c,d=[r['PQ3D'] for r in x]
  ps=(b-a+d-c)/2;pt=(c-a+d-b)/2
  assert abs(ps+pt-d+a)<1e-9
  if n==0:ref=[a,b,c,d]
  r=dict(volume=k,model=n,T00=a,T10=b,T01=c,T11=d,delta_seed=b-a,delta_terrain=c-a,interaction=d-b-c+a,phi_seed=ps,phi_terrain=pt)
  for t,u,p in zip(['00','10','01','11'],[a,b,c,d],ref):
   r['gap_'+t]=u-p;r['change_'+t]=u-p-a+ref[0]
  phi.append(r);print(k,n,*[round(r[j],5) for j in ('T00','T10','T01','T11','phi_seed','phi_terrain','interaction')])
  info=load(v/(x[0]['model']+'_'+k+'.json'))
  meta={int(g[0]):g for g in info['GT']}
  pix=defaultdict(Counter)
  for g,p,h in info['edges']:pix[int(p)][int(g)]=int(h)
  owned=Counter()
  for p,gg in pix.items():
   if len(gg)>1:
    owner=max(gg,key=gg.get)
    for g in gg:
     if g!=owner:owned[g]+=gg[g]
  for mode in ['strict','sens']:
   p=defaultdict(set);g=defaultdict(list)
   for rr in csv.DictReader(open(w/f'{k}_{n}_W_2.csv')):
    i,j=int(rr['gt']),int(rr['obj'])
    if mode=='sens' and (int(rr['W'])<8 or float(rr['purity'])<.01):continue
    p[j].add(i);g[i].append((j,rr))
   for i,m in meta.items():
    exc=[r for j,r in g[i] if len(p[j])==1]
    others=set().union(*(p[j] for j,r in g[i]))-{i}
    l=len(g[i]);ne=len(exc)
    cat=0 if not l else (1 if ne else 2) if l==1 else (3 if ne==l else 4 if ne else 5)
    row=dict(volume=k,model=n,mode=mode,gt=i,touch=int(m[6]>0),vox=m[1],z=m[4],elong=m[5],faces=m[6],matched=int(m[-1]),Z=cat,exclusive=int(ne>0),exclusive_coverage=sum(float(t['coverage']) for t in exc),max_excl_nm3=max([float(t['W_nm3']) for t in exc]+[0]),purity=max([float(t['purity']) for j,t in g[i]]+[0]),partners=','.join(map(str,sorted(others))),n_seeds=l,foreign_dominant_fraction=owned[i]/m[1])
    states.append(row);z[n,mode,i]=row
 for i,j in [(0,1),(0,2),(0,3),(1,3),(2,3)]:
  for mode in ['strict','sens']:
   for touch in [0,1]:
    ct=Counter()
    for g in meta:
     a,b=z[i,mode,g],z[j,mode,g]
     if a['touch']!=touch:continue
     ct[a['Z'],b['Z'],a['matched'],b['matched']]+=1
    assert sum(ct.values())==sum(int(m[6]>0)==touch for m in meta.values())
    for l,h in itertools.product(range(6),repeat=2):
     loss,rec=ct[l,h,1,0],ct[l,h,0,1]
     trans.append(dict(volume=k,mode=mode,touch=touch,src=i,dst=j,before=l,after=h,new_FN=loss,recovered=rec,both_FN=ct[l,h,0,0],both_TP=ct[l,h,1,1],net=loss-rec))
save('d7_scores.csv',scores);save('d7_decomposition.csv',phi);save('d8_identity.csv',states);save('d8_transitions.csv',trans)

