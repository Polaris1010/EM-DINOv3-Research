import csv,math,statistics as st,hashlib
from pathlib import Path
d=Path(__file__).resolve().parent
def rows(p):
 with p.open()as f:return list(csv.DictReader(f))
allrows=rows(d/'ALL_MODELS.csv')
assert len(allrows)==63
sets=[]
for m in ('zs','ft','ais'):
 a=rows(d/m/'metrics.csv')
 assert len(a)==21 and a==[r for r in allrows if r['model']==m]
 b={r['volume']:r for r in a}
 assert len(b)==21
 me=[k for k in b if k.startswith('me2-')]
 mb=[k for k in b if '-' not in k]
 assert len(me)==11 and len(mb)==6 and 'salivary_gland' in mb and 'me2-pyra_test01' in me
 sets.append({k:int(b[k]['TP'])+int(b[k]['FN'])for k in me+mb})
 for k in me+mb:
  r=b[k];t,f,n=[int(r[i])for i in ('TP','FP','FN')]
  assert math.isclose(float(r['RQ']),2*t/(2*t+f+n)) and math.isclose(float(r['PQ3D']),float(r['RQ'])*float(r['SQ']))
 groups={k.split('_')[0]for k in me}
 assert len(groups)==8
 for name,z in [('ME2-10',[[k]for k in me if 'pyra' not in k]),('ME2-11',[[k]for k in me]),('MB1-6',[[k]for k in mb]),('ME2-8',[[k for k in me if k.split('_')[0]==g]for g in groups])]:
  for field in list(b[name])[2:]:
   avg=st.mean(st.mean(float(b[k][field])for k in q)for q in z)
   assert math.isclose(avg,float(b[name][field]),abs_tol=1e-9),(m,name,field)
  print(m,name,*[round(float(b[name][f]),4)for f in ['mSA','PQ3D','Dice3D']])
assert sets[0]==sets[1]==sets[2]
print('51/51 rows and all macro means verified')

