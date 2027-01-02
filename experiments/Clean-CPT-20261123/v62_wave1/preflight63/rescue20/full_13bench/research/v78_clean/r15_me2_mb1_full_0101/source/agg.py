from hist import *
import statistics as st
Q=X/'metrics';P=X/'paper';E=X/'tem';J=X/'audit'
modules=models+native
families=native+['IB','ZIB','PIB','H']
views=['R0-V0','R7-V0','R7-V15'];v2=['R0-2D-V0','R7-2D-V0']
me=ref.me+[pyra];mb=ref.mb
subjects={x['case_id']:x['dataset'] for x in tab(J/'release.csv')}
ids={x['image_id']:x for x in tab(E/'manifest_100.csv')}
assert len(subjects)==11 and len(set(subjects.values()))==8
def family(m):return m.split('-')[0] if m in models else m
def seed(m):return 20261000+int(m[-2:]) if m in models else None
def look(m,dimension=3):return (views if dimension==3 else v2) if m in models else ['native']
def path(m,k):return E/'scored'/m/(k+'.json') if k in ids else X/'rows'/(m+'_'+k+'.json')
def rec(m,k):
 a=path(m,k)
 if not a.exists():return []
 obj=read(a)
 return obj if k in ids else obj['views']
def expected():
 return {(m,k,v) for m in modules for k in me+mb+list(ids) for v in look(m,2 if k in ids else 3)}
def group(k):
 return 'TEM-100' if k in ids else 'Pyra' if k==pyra else 'ME2-10' if k in me else 'MB-1-3D6'
def verify(m,k,x):
 r=dict(x);ev=r.pop('evidence',None)
 assert r['case']==k and r['model']==m
 if ev:
  g=dict(ev['g']);p=dict(ev['p']);h={(i,j):v for i,j,v in ev['h']}
  assert len(g)==r['GT'] and len(p)==r['pred']
  assert sum(h.values())<=min(sum(g.values()),sum(p.values()))
  n=len(g)+len(p)
  for t in range(50,96,5):
   a=matching(g,p,h,t)
   assert abs(len(a)/(n-len(a))-r['SA'+str(t)])<1e-8
   if t==50:
    assert r['TP']==len(a)
    val=sum(h[i,j]/(g[i]+p[j]-h[i,j]) for i,(j,_) in a.items())
    assert abs(val/(r['TP']+.5*(r['FP']+r['FN']))-r['PQ'])<1e-8
  assert abs(2*sum(h.values())/(sum(g.values())+sum(p.values()))-r['Dice'])<1e-8
 assert abs(sum(r['SA'+str(t)] for t in range(50,96,5))/10-r['mSA'])<1e-8
 assert r['FP']+r['TP']==r['pred'] and r['FN']+r['TP']==r['GT']
 if r['TP']==0:r['SQ']=None
 if r['TP']:assert abs(r['PQ']-r['SQ']*r['RQ'])<1e-8
 r.update(seed=seed(m),arm=family(m),dataset=group(k),integer_check='PASS' if ev else 'RECEIPT_ONLY')
 return r
main=['PQ','mSA','Dice']
sa=['SA'+str(i) for i in range(50,96,5)]
common=main+['SQ','RQ','Recall','IoU','F1_50','F1_75','shared_rate','split_rate']+sa
counts=['TP','FP','FN','GT','pred','merge_FN','split_FN','mixed_FN','bgFP','overlapping_FP','fragment_FP','smallTP','smallN','small_pred','small_predTP','split_count']
def avg(ns,fn=mean):
 return fn(ns) if ns and all(isinstance(x,(int,float)) for x in ns) else None
def summary(rs,d,m,v,ks):
 sub=[rs.get((m,k,v),{}) for k in ks]
 z=dict(dataset=d,model=m,arm=family(m),seed=seed(m),view=v,coverage=sum(bool(s) for s in sub),target=len(ks))
 if z['coverage']<len(ks):return z
 for a in common:
  vals=defaultdict(list)
  for k,s in zip(ks,sub):vals[subjects[k] if d=='ME2-8' else k].append(s.get(a))
  z[a]=avg([avg(t) for t in vals.values()])
  if a in main and d=='ME2-8':
   assert abs(z[a]-sum(sum(r)/len(r) for r in vals.values())/8)<1e-8
 for a in counts:z[a]=avg([s.get(a) for s in sub],sum)
 if d!='TEM-100' and z.get('smallN') is not None:
  sm=defaultdict(list)
  for r in sub:
   if r['smallN']:sm[subjects.get(r['case'],r['case'])].append(r['smallTP']/r['smallN'])
  z['small_groups']=len(sm);z['small_macro']=avg([mean(q) for q in sm.values()])
  for size in ['small','other']:
   for k,num,den in [('recall','smallTP','smallN'),('precision','small_predTP','small_pred')]:
    def pair(row):
     if size=='small':return row[num],row[den]
     return row['TP']-row[num],row['GT' if k=='recall' else 'pred']-row[den]
    x,y=pair(z);z[size+'_'+k+'_pool']=x/y if y else None
    q=[x/y for x,y in map(pair,sub) if y];z[size+'_'+k+'_macro']=avg(q);z[size+'_'+k+'_n']=len(q)
 return z
def pool(rr):
 g=defaultdict(list)
 for r in rr:g[r['dataset'],r['arm'],r['view']].append(r)
 out=[]
 for (ds,a,v),s in g.items():
  assert len(s)==(1 if a in native else 3)
  z=dict(dataset=ds,arm=a,view=v,seeds=len(s),coverage=sum(x['coverage'] for x in s),target=sum(x['target'] for x in s))
  for k in dict.fromkeys(k for x in s for k in x if k not in (*z,'model','seed')):
   vs=[x.get(k) for x in s];z[k]=avg(vs);z[k+'_sd']=avg(vs,stdev) if len(vs)>1 else None
  out.append(z)
 return out
sets={'ME2-10':ref.me,'Pyra':[pyra],'ME2-11':me,'ME2-8':me,'MB-1-3D6':mb,'TEM-100':list(ids)}
def build(rs):
 r=[summary(rs,d,m,v,ks) for d,ks in sets.items() for m in modules for v in look(m,2 if d=='TEM-100' else 3)]
 ix={(x['dataset'],x['model'],x['view']):x for x in r}
 for m in modules:
  for v in look(m):
   for a in main:
    val=ix['ME2-11',m,v].get(a)
    if val is not None:assert abs(val-(10*ix['ME2-10',m,v][a]+ix['Pyra',m,v][a])/11)<1e-8
   if v==views[2]:continue
   vtem=v.replace('-V0','-2D-V0')
   t,u=ix['TEM-100',m,vtem],ix['MB-1-3D6',m,v]
   z=dict(dataset='MB-1-All7',model=m,arm=family(m),seed=seed(m),view=v,coverage=u['coverage']+int(t['coverage']==100),target=7)
   if z['coverage']==7:
    for a in main:
     z[a]=(6*u[a]+t[a])/7
     assert abs(z[a]-mean([rs[m,k,v][a] for k in mb]+[sum(rs[m,k,vtem][a] for k in ids)/100]))<1e-8
   r.append(z)
 return r
def effects(r,rs):
 out=[]
 for ds in list(sets)+['MB-1-All7']:
  for s in (15,16,17):
   rows={(x['arm'],x['view'].replace('-2D','')):x for x in r if x['dataset']==ds and x['seed']==20261000+s}
   def delta(m,v,n,t):return [(m,v,1),(n,t,-1)]
   contrasts={a+' R7-R0':delta(a,views[1],a,views[0]) for a in families[4:]}
   contrasts['interaction']=contrasts['IB R7-R0']+delta('H',views[0],'H',views[1])
   for v in views[:2]:
    for a,b in [('IB','PIB'),('IB','H'),('ZIB','IB')]:contrasts[a+'-'+b+' '+v]=delta(a,v,b,v)
   if ds not in ['TEM-100','MB-1-All7']:
    for a in families[4:]:contrasts[a+' V15-V0']=delta(a,views[2],a,views[1])
   for e,c in contrasts.items():
    z=dict(dataset=ds,seed=20261000+s,effect=e)
    for a in main+['TP','FP','FN','merge_FN','split_FN','bgFP','shared_rate','small_recall_pool']:
     if all(rows[m,v].get(a)!=None for m,v,w in c):z[a]=sum(w*rows[m,v][a] for m,v,w in c)
    if 'PQ' in z and ds in sets and ds!='TEM-100':
     d=defaultdict(list)
     for k in sets[ds]:
      d[subjects.get(k,k)].append(sum(w*rs[m+'-'+str(s),k,v]['PQ'] for m,v,w in c))
     vals=[mean(t) for t in d.values()]
     z.update(positive=sum(v>1e-8 for v in vals),tie=sum(abs(v)<=1e-8 for v in vals),negative=sum(v< -1e-8 for v in vals),by_source=json.dumps({k:mean(t) for k,t in d.items()}))
    out.append(z)
 return out
def allrows():
 result={}
 for m in modules:
  for k in me+mb+list(ids):
   for row in rec(m,k):
    key=m,k,row['view']
    assert key not in result
    result[key]=verify(m,k,row)
 miss=expected()-set(result);extra=set(result)-expected()
 key=lambda arr:[dict(model=m,case=k,view=v) for m,k,v in sorted(arr)]
 for p,y in [(J/'missing.csv',miss),(J/'unexpected.csv',extra),(E/'missing_keys.csv',{t for t in miss if t[1] in ids})]:
  if y:write(p,key(y))
  else:p.write_text('model,case,view\n')
 assert not extra
 return result
if __name__=='__main__':
 rs=allrows();print('recounted',len(rs))
 rr=build(rs)
 print(len(rr),'seed summaries')
 ef=effects(rr,rs);po=pool(rr)
 write(J/'score_recompute.csv',[{k:r.get(k) for k in ['model','case','view','integer_check','PQ','mSA','Dice','TP','FP','FN']} for r in rs.values()])
 if len(rs)<3480 and '--publish' not in sys.argv:sys.exit(0)
 write(Q/'per_case.csv',[r for (m,k,v),r in rs.items() if k not in ids])
 write(E/'per_image.csv',[r for (m,k,v),r in rs.items() if k in ids])
 write(Q/'per_seed.csv',rr);write(Q/'summary.csv',po)
 write(Q/'paired_effects.csv',ef)
 write(E/'per_seed.csv',[z for z in rr if z['dataset']=='TEM-100'])
 write(Q/'size_analysis.csv',[z for z in rr if z['dataset'] not in ['MB-1-All7','TEM-100']])
 write(Q/'error_types.csv',[{j:r.get(j) for j in ['model','case','view']+counts+['shared_rate','split_rate','post_ws_6conn_resplit_rate']} for (m,k,v),r in rs.items() if k not in ids])
 for ds,f in zip(list(sets)+['MB-1-All7'],['me2_10','pyra','me2_11','me2_8','mb1_3d6','summary','mb1_all7']):
  write((E if ds=='TEM-100' else Q)/(f+'.csv'),[z for z in po if z['dataset']==ds])
 write(Q/'mb1.csv',[z for z in po if z['dataset'] in ['MB-1-3D6','MB-1-All7','TEM-100']])
