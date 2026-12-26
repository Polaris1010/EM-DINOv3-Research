import json,os,csv,statistics as st,math,hashlib
from pathlib import Path
from collections import Counter
w=Path(os.environ['w']);o=Path(os.environ['o']);r=Path(os.environ['r'])
cases=sorted(json.load(open(r/'DATA_MANIFEST.json'))['fold']['val'])
assert set(cases)=={'me2-'+k+'_val01' for k in 'beta macro jurkat mossy podo sperm stem pyra'.split()}|{'me2-pyra_val0'+str(i) for i in (2,3,4)}
models=dict(R00='C0_FG1_10k',R01='R01_FG1_10k',R10='R10_FG1_10k',R11='R11_FG1_10k',N0='N0_10k',C9='C9_FG1_10k')
def src(k):return k[4:].split('_')[0]
sources=sorted(set(map(src,cases)))
t=list(csv.DictReader(open(w/'internal.csv')))
assert len(t)==132
a={(v['model'],v['case'],v['view']):v for v in t}
data={}
for m,j in models.items():
 for k in cases:
  p=(o if m=='R00' else w/'val')/(j+'_'+k)
  q=json.load(open(p/'pipeline.json'))
  raw=json.load(open(p/'BCD.json'))
  assert len(raw)==2 and (p/'READY').is_file()
  for b in raw:
   v=b['volume'];row=a[j,k,v]
   assert b['case']==k and b['model']==j and b['path']=='BCD'
   assert all(float(row[n])==b[n] for n in ['PQ','TP','FP','FN','mSA','Dice','RQ'])
   assert b['TP']+b['FN']==b['GT'] and b['raw']==int(row['seed_raw'])
   assert abs(b['referencePQ']-b['PQ'])<1e-8
   if b['TP']:assert abs(b['SQ']*b['RQ']-b['PQ'])<1e-8
   assert 0<=b['PQ']<=1 and 0<=b['mSA']<=1
   data[m,k,v]=b
assert len(data)==132
views=['V0','V15']
def avg(m,v,g,key='PQ'):
 xs=[(src(k),data[m,k,v][key]) for k in cases]
 if any(x is None for _,x in xs):return None
 if g=='eight':return st.mean(st.mean(x for s,x in xs if s==a)for a in sources)
 return st.mean(x for s,x in xs if g=='all' or (s=='pyra')==(g=='pyra'))
groups=['eight','all','seven','pyra']
metrics='PQ mSA Dice SQ RQ TP FP FN miss split merge'.split()
def write(name,rows):
 import io
 buf=io.StringIO();c=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n');c.writeheader();c.writerows(rows)
 b=buf.getvalue().encode();path=w/name
 if not path.exists():
  tmp=path.with_suffix('.tmp'+str(os.getpid()));tmp.write_bytes(b);os.link(tmp,path);tmp.unlink()
 assert path.read_bytes()==b
out=[]
for m in models:
 for v in views:
  for g in groups:
   out.append(dict(model=m,view=v,weight=g,**{key:avg(m,v,g,key) for key in metrics}))
  print(m,v,*[round(avg(m,v,g),5) for g in groups],round(avg(m,v,'eight','mSA'),5))
write('internal_macro.csv',out)
