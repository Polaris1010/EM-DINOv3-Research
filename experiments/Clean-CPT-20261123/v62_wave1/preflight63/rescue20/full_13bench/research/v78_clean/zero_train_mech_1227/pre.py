from core import *
import datetime
stages={'S0':'identity or wrong inputs; cached vs replay,44 keys','F0':'amplitude vs seed dependence;33 patches,11 cases','F1':'attenuation vs sign;0.08/0.05 vs unit and negative;176','F2':'amplification vs global OOD;fixed rho,66','G0':'label units vs activation;packed targets vs independent recomputation','G1':'max scaling vs common clip;complete instances;violation and reversal','G2':'residual vs shared subtraction;within bins and paired deltas;11 cases','E0':'phase vs interpolation;coordinate roundtrip and analytical controls','E1':'complement vs repeat A/random;source AP;256 target windows','E2':'ABBA vs ABAB/B/random;paired AP and contamination','E3':'phase vs readout;A/Bxy/ABAB vs ABBA;198','FINAL':'common support vs filtering;8 source PQ V0 and V15;single falsifier'}
def audit(s,status,findings,inp,out,failures=None):
 with (U/'audit/stage_reviews.jsonl').open('a') as f:
  rec=dict(stage=s,status=status,time=datetime.datetime.now(datetime.timezone.utc).isoformat(),modules=read(U/'audit/modules.json'),design=stages[s],inputs=inp,outputs=out,findings=findings,failures=failures,alternative=stages[s].split(';')[0],unverified='independent replication, historical git HEAD',next='no training; verify matched support',confidence='pending' if status=='OPEN' else 'single reviewer; internal only')
  f.write(json.dumps(rec)+'\n')
if __name__=='__main__':
 for s in stages:audit(s,'OPEN','preregistered',sha(U/'pre.py'),{})
 assert read(R/'DATA_MANIFEST.json')['fold']['val']==V
 w={}
 for m,(home,n) in M.items():
  code=home/(name(m)+'.generated.py')
  seed=20261016 if m=='16' else 20261015
  meta=read(ck(m).parent/'DONE.json')
  assert meta['actual']==10000 and meta['arm']==('N1' if m=='P' else 'N2') and f'seed={seed}' in code.read_text()
  hh=sha(ck(m))
  w[m]=dict(path=str(ck(m)),sha=hh,seed=seed,code=sha(code),arm=meta['arm'])
  for k in V:
   q=read(folder(m,k)/'READY')
   assert q['checkpoint']==hh and q['case']==k and q['model']==name(m)
   assert all(list(t.shape)==list(props(k)['shape_before_cropping']) for t in cached(m,k))
  print(m,hh,seed)

 pairs=[a for a in csv.DictReader((D/'all_newly_merged_pairs.csv').open()) if a['case'] in V]
 assert len(set((x['case'],*sorted((x['gt1'],x['gt2']))) for x in pairs))==len(pairs)==390 and sum(int(x['direct_contact']) for x in pairs)==124
 table(U/'fusion/fixed.csv',pairs)
 p=dict(version='R7.1227',head=None,weights=w,protocol='B>.85 C<.50 D>.25 26-CC >=20; watershed -D support B>.5 6CC; V0/V15 ceil(15e6/prod) pre-ROI. valid-only IoU>=.5, mSA50:5:95. primary equal8 PQ V0; V15 deployment. no fitting. BF16 FP32 fusion. no TTA.',val=V,inputs={k:dict(spacing=spacing(k),props=sha(T/(k+'.pkl')),input_sha=sha(T/(k+'.npy')),metadata=rs.cases[k],native_sha=[rs.sums[rs.cases[k][x]] for x in ['image','instances','mask'] if rs.cases[k][x]]) for k in V},sources={str(t):sha(t) for t in [B/'predict.py',B/'decode.py',B/'border_gate.py',O/'score.py',Path('real_fusion.py'),Path('../interfaces.py'),H/'phase.py',R.parent/'prep77.py',R/'cem.py',B/'labels.py',U/'core.py']})
 dump(U/'protocol.json',p)
 audit('S0','PASS','44 READY identities and shapes verified; 390/124 historical IDs pending independent reconstruction',w,sha(U/'protocol.json'))
 print('S0 PASS')
