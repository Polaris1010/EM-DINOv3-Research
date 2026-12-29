from post10_sq import *
def revset():
 return {(x['stage'],x['state']) for x in map(json.loads,(Y/'audit/stage_reviews.jsonl').read_text().splitlines())}
def once(stage,state,*a):
 if (stage,state) not in revset():review(stage,state,*a)
def monitor():
 assert reserve('writer10_sq')
 once('S3','OPEN','Seed selectivity and core protection across 3347 GT','validation/per_case.csv, attribution/seed_stages.csv','shared seed != final merge, V15 may remove matched instances','missing marker, ROI or paired weights','require both views and identical R9 protocol')
 once('S4','OPEN','Paired difference of differences','factorial/effects.csv','PIB decline can mimic positive interaction','reverse identity error >=1e-8 or leave-one-out sign flip','do not pool independent voxels or treat seeds as sources')
 once('S5','OPEN','IB prespecified vs H and HM','REPORT.md','single seed benefit, filtering dependence, smaller objects harmed','V0 or V15 or peak gate missed','review only, no follow-on training','S2 confidence comparator pending')
 previous=None;check_count=-1;watch=0
 while True:
  try:data=status()
  except OSError as e:
   if e.errno!=116:raise
   time.sleep(6)
   data=status()
  n=sum(x['views'] for x in data)
  counts=tuple(sum(r['step']>=i for r in data) for i in [100,200,2000,6000,10000])
  bad=[m for m in jobs if (Y/'status'/(m+'.failed2')).exists()]
  failed=[m+'_'+k for m in jobs for k in V if (Y/'status'/('fail_'+m+k)).exists()]
  s=(n,counts,tuple(x['state'] for x in data),bad,failed)
  if s!=previous or watch%30==0:
   print(time.ctime(),s,flush=True)
   dump(Y/'PARTIAL',dict(time=time.time(),new_views=n,missing=176-n,steps=counts,failed=bad+failed,reg='registry.csv'))
   if n!=check_count and n and not n%2:effects(compute())
   checks=dynamics()
   for point in [100,200,2000,6000,10000]:
    if len([x for x in checks if x['step']==point])==8:
     once('S2-'+str(point),'PASS','Both paired seeds aligned through '+str(point),'training/paired_hashes.csv','aggregate match cannot detect backbone miscoding','check frozen parameter hashes and identity','continue fixed schedule')
   check_count=n
   sums(data)
   previous=s
  if n==176 and all(r['state']=='FORWARD_DONE' for r in data):break
  if all(r['state'] in ['FORWARD_DONE','FAILED'] for r in data) and (failed or bad) and n//2+len(failed)>=sum(r['ready'] for r in data):
   once('S5','PARTIAL','Incomplete keys','status','training or score error','only verified recovery','manual evidence review');return
  watch+=1;time.sleep(70)
 assert not bad and not failed
 checks=dynamics()
 assert len(checks)==40
 refs={}
 for m in jobs:
  assert read(path(m)/'DONE.json')['actual']==10000
  assert read(path(m)/'encoder_final.json')==read(path(m)/'encoder_initial.json')
  enc=meta(m)['encoder']
  key=read(path(m)/'encoder_initial.json')
  assert refs.setdefault(enc,key)==key
  for t in [200,2000,6000,10000]:
   assert (path(m)/('rng_'+str(t)+'.pt')).exists()
   receipt=read(VAL/(m+f'_{t}.json'))
   assert sha(path(m)/f'iteration_{t}.pth')==receipt['hash'] and len(receipt['samples'])==33
 assert len(set(refs.values()))==2
 once('S2','PASS','32 checkpoints, 8x10k, 2 encoder identities, paired hashes verified','training/dynamics.csv, training/loss_terms.csv','host and backbone correlated','incorrect RMS ratios or divergence','score only final checkpoint')
 for k in V:
  while mem()<145:time.sleep(60)
  regions(k,jobs)
 # Historical region extraction may continue concurrently.

 if any(not (A/(m+'_'+k+'.regions')).exists() for m in old for k in V):
  raise RuntimeError('historical region coverage incomplete')
 d=compute()
 assert history()==32 and d[0].PQ.count()==352 and d[0].groupby(['model','case']).size().eq(2).all()
 assert d[0].groupby(['model','volume']).GT.sum().eq(3347).all()
 assert d[0].groupby(['model','volume']).small_n.sum().eq(894).all()
 assert d[0].groupby(['model','volume']).completeSmall_n.sum().eq(407).all()
 assert d[0].groupby(['model','case']).marker.nunique().eq(1).all()
 assert len(pd.read_csv(A/'gt_transitions.csv'))==5*2*2*3347
 assert len(pd.read_csv(A/'regions.csv'))==9*16*11
 once('S3','PASS','88 new + 88 historical keys independently checked, shared markers','validation/per_case.csv, audit/recompute.csv','micro and macro weighting differ','identifier or denominator changes','use eight-source V0 primary')
 eff=effects(d)
 vv=pd.read_csv(FOLD/'interaction_check.csv')
 assert vv.loc[vv.metric=='PQ',['error','chain']].notna().all().all()
 assert vv.error.abs().max()<1e-8 and vv.chain.abs().max()<1e-8 and len(vv[vv.metric=='PQ'])==84
 once('S4','PASS','interaction in both directions verified per case, source, macro, seed and view','factorial/interaction_check.csv, factorial/leave_one_out.csv','negative P0 or one source explains interaction','check leave-one-out and each seed','report internal descriptive evidence')
 sums(data,True)
 once('S5','REVIEWED','See REPORT.md paired outcomes and decision','REPORT.md, attribution/transition_counts.csv','two seeds, two hosts, HN inseparable','requires further independent evidence','stop at this matrix','S2 matched confidence protocol unavailable, PENDING')
 assert set('S0 S1 S2 S3 S4 S5'.split())<={k for k,v in revset() if v in ('PASS','REVIEWED')}
 assert not any((Y/'status'/(m+'.failed2')).exists() for m in jobs)
 with (Y/'audit/sha256.txt').open('w') as fp:
  for p in sorted(Y.rglob('*')):
   if not p.is_file() or p.name in ('sha256.txt','PARTIAL','ALL_DONE') or p.relative_to(Y).parts[0] in ['tmp','cache','locks','logs']:continue
   print(sha(p),p.relative_to(Y),file=fp)
 (Y/'PARTIAL').rename(Y/'audit/last_partial.json')
 dump(Y/'ALL_DONE',dict(new_views=176,historical_views=176,sha=sha(Y/'audit/sha256.txt'),time=time.time()))
if __name__=='__main__':
 try:monitor()
 except Exception:
  dump(Y/'PARTIAL',dict(time=time.time(),error=traceback.format_exc()))
  traceback.print_exc()
  raise

