from vol import *
from independent import *
from statistics import mean,stdev
from collections import defaultdict,Counter
def cross(base,arms,tag):
 cases=sorted(keys)
 file=base/'per_plane.csv'
 assert sha(base/'planes.csv')==sha('f5/planes.csv')
 w=read('audit/ph_gate.json')['weights']
 stats=[];hist=[]
 def key(r):return tuple(str(r[i]) for i in ('model','case','z','context','view','GTpolicy'))
 df=tab(file);data={key(r):r for r in df}
 assert len(data)==len(df)==len(arms)*1320
 for k in cases:
  for a in arms:
   for seed in ['15','16','17']:
    m=a+'-'+seed;f=base/'scores'/(m+'_'+k+'.json');d=read(f)
    assert len(d['logs'])==5 and len(d['rows'])==40
    for t in d['logs']:
     assert t['checkpoint']==w[m] and t['model']==m and t['case']==k
     assert t['CNN_REAL']==t['CNN_REPEAT'] and t['VFM_REAL']==t['VFM_REPEAT']
     for c in ('REAL','REPEAT'):
      sig=t[c]
      src=base/m/(k+'_'+str(t['z'])+'_'+c+'.npy')
      assert sha(src)==sig,(src,sig)
    for r in d['rows']:
     b=data[key(r)];assert str(r.get('PQ',''))==b['PQ']
     if r.get('PQ') is None:assert r['condition']=='DOUBLE_EMPTY_NA'
     hist.append(r)
    stats.append(dict(model=m,case=k,hash=sha(f),pairs=5,views=40,hashes_verified=10))
 write('audit/'+tag+'_receipts.csv',stats)
 save('audit/'+tag+'_views.json',hist)
 print(tag,len(hist),'PASS')
def validate():
 rows=read('audit/f5prev_views.json')+read('audit/f5ph_views.json')
 tab0=tab('ph_2x2x2_factorial.csv')
 assert len(rows)==5280
 group=defaultdict(list);cases=defaultdict(set);planes=defaultdict(set)
 for r in rows:
  k=r['case']
  if k=='me2-jurkat_val01' and int(r['z'])==638:continue
  cases[r['source']].add(k);planes[k].add(r['z'])
 for r in rows:
  k=r['case']
  if k=='me2-jurkat_val01' and int(r['z'])==638:continue
  assert 0<=r['PQ']<=1
  v=(r['GTpolicy'],r['view'][:2],int(r['seed']),r['source'],r['arm']+'_'+r['context'])
  group[v].append(r['PQ']/(len(planes[k])*len(cases[r['source']])))
 assert len(group)==768 and sum(map(len,planes.values()))==54 and len(cases)==8
 out=[]
 for q in tab0:
  diffs=[];seedvals=[]
  for seed in (15,16,17):
   sources=[]
   for s in cases:
    def val(a,c):return sum(group[q['policy'],q['decoder'],seed,s,a+'_'+c])
    def calc(c):
     p,h,i,b=[val(a,c) for a in ('PH','H','PIB','IB')]
     return [(p+h+i+b)/4,(h+b-p-i)/2,(i+b-p-h)/2,(b-i)-(h-p)]
    x,y=calc('REAL'),calc('REPEAT')
    D={a:(val(a,'REPEAT')-val(a,'REAL')) for a in ['PH','H','IB','PIB']}
    e={k:(x[l]+y[l])/2 for l,k in enumerate(['','E','S','ES'])}
    e.update({k:y[l]-x[l] for l,k in enumerate(['Z','EZ','SZ','ESZ'])})
    e.update({'delta_'+a:v for a,v in D.items()})
    t=q['metric'];sources.append(e[t]*100 if t in e else val(*t.split('_')))
   seedvals.append(mean(sources))
   diffs.append(abs(seedvals[-1]-float(q['seed'+str(seed)])))
  diffs.extend([abs(mean(seedvals)-float(q['mean'])),abs(stdev(seedvals)-float(q['std']))])
  out.append(dict(metric=q['metric'],decoder=q['decoder'],policy=q['policy'],max_error=max(diffs)))
 assert len(out)==76 and max(i['max_error'] for i in out)<1e-8
 write('audit/factor_recount.csv',out);print('independent pass',max(i['max_error'] for i in out))
if __name__=='__main__':
 if sys.argv[1]=='prev':cross(A/'f5',['H','PIB','IB'],'f5prev')
 else:cross(X/'f5',['PH'],'f5ph');validate()
