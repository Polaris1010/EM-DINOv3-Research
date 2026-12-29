from pathlib import Path
import csv,hashlib,json,subprocess,math,shutil
from statistics import mean
d=Path(__file__).resolve().parent
c=d.parent
x=c.parent
def rows(p):
 with p.open() as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def idx(r):return r['model'],r['case'],r['view']
def no_job(name):
 return subprocess.run(['tmux','has-session','-t','='+name],capture_output=True).returncode!=0
a=json.loads((x/'ALL_DONE').read_text())
assert a['views']==256 and a['scores']==sha(x/'per_case.csv')
assert all(no_job(s) for s in ['r10_compare16','r10_native16'])
allrows=rows(d/'by_volume.csv')
t={idx(r):r for r in allrows}
assert len(t)==len(allrows)==320
cases=set(json.loads((x/'manifest.json').read_text())['keys'])
assert len(cases)==16 and not any('pyra' in k.lower() for k in cases)
assert set(r['case'] for r in allrows)==cases
for r in rows(x/'per_case.csv'):
 b=t[idx(r)]
 for m in ['PQ','mSA','Dice','RQ','TP','FP','FN','GT','F150','F175','pred']:
  assert abs(float(r[m])-float(b[m]))<1e-10
for r in allrows:
 assert sha(Path(r['receipt']))==r['sha256']
 assert (r['view']=='native')==r['model'].startswith(('uSAM2','MitoNet'))
 assert abs(float(r['F150'])-float(r['RQ']))<1e-8
mac=rows(d/'macro.csv')
assert len(mac)==56
for r in mac:
 m=r['model'];n=int(r['target'])
 g=[m] if '-avg' not in m else [m[:-3]+s for s in ['15','16']]
 cells=[a for a in allrows if a['dataset']==r['dataset'] and a['model'] in g and a['view']==r['view']]
 assert n==int(r['n'])==int(r['completed']) and len(cells)==n*len(g)
 for f in ('mSA','PQ','Dice','RQ','F150','F175','recall','SQ'):
  vals=[float(a[f]) for a in cells if a[f]]
  if vals:assert abs(mean(vals)-float(r[f]))<1e-10
  else:assert not r[f]
 for f in ['TP','FP','FN','GT','pred']:
  assert sum(int(a[f]) for a in cells)==float(r[f])*len(g)
 if m not in g or r['view']=='native':print(r['dataset'],m,r['view'],*(round(float(r[f]),5) for f in ('mSA','PQ','Dice','SQ','RQ','TP','FP','FN')))

archive=c/'prior_rollup'
archive.mkdir(exist_ok=True)
for fn in ('REPORT.md','by_volume.csv','macro.csv','paired_interim.csv'):
 f=c/fn; dst=archive/fn
 if f.is_file() and not dst.exists():shutil.copy2(f,dst)
 if (d/fn).is_file():
  temp=c/(fn+'.new')
  shutil.copy2(d/fn,temp)
  assert sha(temp)==sha(d/fn)
  temp.replace(f)
 elif fn=='paired_interim.csv':
  temp=c/(fn+'.new')
  with temp.open('w',newline='') as fh:
   w=csv.DictWriter(fh,list(mac[0]));w.writeheader()
   w.writerows(r for r in mac if r['view']=='native' or r['model'].endswith('-avg'))
  temp.replace(f)
print('PASS',len(t),len(mac))
