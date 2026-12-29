from finish9 import *
def publish(p,data):
 tmp=p.with_name(p.name+'.partial.'+str(os.getpid()))
 with tmp.open('xb') as w:
  w.write(data);w.flush();os.fsync(w.fileno())
 assert tmp.read_bytes()==data and not p.exists()
 os.rename(tmp,p)
def final():
 assert reserve('final9')
 e=Y/'external'
 h=read(e/'COMPLETE.json')
 assert h['sha']==sha(e/'per_case.csv') and h['n']==256
 c=rows(e/'per_case.csv')
 assert len(c)==len(set((x['case'],x['model'],x['view']) for x in c))==256
 assert not any('pyra' in x['case'] for x in c)
 cp={i['model']:i['checkpoint'] for i in rows(Y/'registry.csv')}
 for t in rows(e/'summary.csv'):
  m=t['model'];ds=t['dataset']
  a=[x for x in c if x['model']==m and x['benchmark']==ds and x['view']==t['view']]
  assert len(a)==int(t['n'])==(6 if ds=='MB1' else 10)
  assert all(x['checkpoint']==cp[m] for x in a)
  for key in ('PQ','mSA','Dice'):
   assert abs(statistics.mean(float(x[key]) for x in a)-float(t[key]))<1e-9
 add('EXT','PASS','locked internal weights','external/per_case.csv '+h['sha']+' 128 keys x2','exposed evaluation sets','matched V0 and V15','read-only; no selection','stop')
 aa=[json.loads(l) for l in (Y/'audit/stage_reviews.jsonl').read_text().splitlines()]
 r={i['stage']:i['status'] for i in aa}
 assert all(r[s] in ('PASS','INCONCLUSIVE') for s in 'S0 S1 S2-200 S2-2k S2-6k S2-10k D0 D1 D2 V F R EXT'.split())
 table(Y/'audit/stage_status.csv',[dict(stage=s,engineering='PASS',scientific=r[s]) for s in r])
 print('passed',r,flush=True)
 publish(Y/'REPORT.md',report().encode())
 files=set()
 for pat in ('*.py','*.json','*.csv','REPORT.md','validation/*.csv','validation/*.json','training/*.csv','training/*/trace.jsonl','training/*/config*.json','training/*/paired*.json','attribution/*.csv','factorial/*.csv','audit/stage*','audit/*.csv','external/*.csv','external/*.json','external/score/*.json','score/*.json','source/**/*.py','source/**/*.patch'):
  files.update(x for x in Y.glob(pat) if x.is_file() and x.name!='sha256.csv')
 hashes=[dict(file=str(f.relative_to(Y)),sha256=sha(f)) for f in sorted(files)]
 for x in rows(Y/'audit/checkpoints.csv'):
  for k,s in [('weight','iteration_{}.pth'),('rng','rng_{}.pt')]:
   hashes.append(dict(file='training/'+x['model']+'/'+s.format(x['step']),sha256=x[k]))
 table(Y/'audit/sha256.csv',hashes)
 publish(Y/'ALL_DONE',json.dumps(dict(internal=176,external=256,models=8,checkpoints=28,review=r,sha=sha(Y/'audit/sha256.csv'),time=time.time())).encode())
 print('ALL_DONE')
if __name__=='__main__':final()
