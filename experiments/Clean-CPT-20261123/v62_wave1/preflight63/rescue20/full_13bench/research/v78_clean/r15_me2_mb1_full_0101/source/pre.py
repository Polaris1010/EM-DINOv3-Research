from node import *
import csv,itertools
from statistics import mean,stdev
A=B/'r14_ext_r7_v0_1231';Y=B/'wave_r11_seed17_1229';PF=B.parents[3];T=B.parents[1]/'benchmark'
def tab(p):return list(csv.DictReader(p.open()))
def write(p,r):
 r=list(r);f=p.with_suffix('.part')
 with f.open('w') as fo:
  w=csv.DictWriter(fo,list(dict.fromkeys(k for a in r for k in a)));w.writeheader();w.writerows(r)
 f.replace(p)
def read(p):return json.loads(p.read_text())
pyra='me2-pyra_test01'
models=[a+'-'+str(i) for a in ['IB','H','PIB','ZIB'] for i in (15,16,17)]
native=['MitoNet-ZS','MitoNet-FT','uSAM2-AIS','uSAM2-APG']
def ck(m):
 r=Y if m.endswith('17') else B/('wave_r8_1227' if m=='H-15' else 'wave_r9_1227' if m=='H-16' else 'wave_r10_1228')
 return r/'training'/m/'iteration_10000.pth'
raw=PF.parents[3]/'clean_cpt_20261123/pyra_full_benchmark_20261130/raw_native_uint8.npy'
inpy=PF/'rescue20/external22/input_me2-pyra_test01/x.npy'
if __name__=='__main__':
 assert sha(A/'manifest_sha256.txt')==read(A/'ALL_DONE')['sha256']
 rows=[]
 for line in (A/'manifest_sha256.txt').read_text().splitlines():
  h,k=line.split('  ',1);p=A/k;assert sha(p)==h
  rows.append(dict(file=k,size=p.stat().st_size,sha256=h))
 assert len(rows)==421
 write(X/'audit/r14_files.csv',rows)
 data=[r for p in (A/'rows').glob('*.json') for r in read(p)['results']]
 assert len(data)==len({(r['view'],r['model'],r['case']) for r in data})==576
 out=[]
 checks=[]
 for s in tab(A/'ext_r7_summary.csv'):
  for i in (15,16,17):
   a=[r for r in data if r['view']==s['view'] and r['seed']==i and r['arm']==s['arm'] and r['dataset']==s['dataset']]
   assert len(a)==(6 if s['dataset']=='MB-1' else 10)
   row=dict(arm=s['arm'],dataset=s['dataset'],view=s['view'],seed=i)
   for c in ['PQ','mSA','Dice','split_rate','shared_rate','bgFP','split_FN','merge_FN','TP','FP','FN','smallN','smallTP']:
    row[c]=(mean if c in ['PQ','mSA','Dice','split_rate','shared_rate'] else sum)(v[c] for v in a)
   row['small_recall']=row['smallTP']/row['smallN'];out.append(row)
  for c in list(row)[4:]:
   v=[b[c] for b in out[-3:]]
   assert abs(mean(v)-float(s[c+'_mean']))<1e-8 and abs(stdev(v)-float(s[c+'_sd']))<1e-8
 for q in tab(A/'audit/R0_anchors.csv'):
  z=mean(r['PQ'] for r in out if r['arm']==q['model'] and r['dataset']==q['dataset'] and r['view']=='R0-V0')
  assert abs(z-float(q['measured']))<1e-8 and round(z,4)==float(q['anchor'])
  checks.append(dict(q,rebuild=z))
 write(X/'audit/r14_rebuild.csv',out);write(X/'audit/anchor_checks.csv',checks)
 print('R14 pass',len(out),len(checks))
 weights={v['model']:v['checkpoint'] for v in tab(A/'audit/cache.csv')}
 for m in models:
  w=ck(m); c=read(w.parent/'config.json')
  assert c['config']['seed']==20261000+int(m[-2:]) and c['config']['half'] and not c['config']['cap']
  assert sha(w)==weights[m] and c['source']==sha(Y/'source/patched/interfaces.py'),m
  print(m,'ok')
 save(X/'audit/weights.json',weights)
 print('inputs')
 import sys
 sys.path.insert(0,str(T/'me2_24576012_r2'));import testset
 os.chdir(PF)
 assert testset.shape(pyra)==(500,4096,4096) and testset.spacing(pyra)==[30,8,8]
 assert testset.load24(pyra,'image').shape==testset.shape(pyra)
 write(X/'audit/release.csv',testset.case.values())
 save(X/'audit/input_pyra.json',dict(raw=sha(raw),x=sha(inpy),props=sha(inpy.parent/'props.json'),archive=testset.sha[testset.case[pyra]['image']]))
 print('ready')