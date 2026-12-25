import csv,os,json,hashlib,io,math,zipfile
from pathlib import Path
import pandas as pd
W=Path(os.environ['w'])
R=Path(os.environ['r']); O=Path(os.environ['o']); D=Path(os.environ['d'])/'v24576012'
def sha(b):return hashlib.sha256(b).hexdigest()
M='N0_10k P0_FG1_10k C0_FG0_10k C0_FG1_10k C7_FG1_10k C9_FG1_10k'.split()
V=['me2-'+s+'_val01' for s in 'beta jurkat macro mossy podo sperm stem'.split()]+[f'me2-pyra_val0{i}' for i in range(1,5)]
P=['BCD','P0-EDT','P1-EDT']
T=['T01','T10','T11']
def run():
 files={};registry=[]
 def add(name,b):
  if isinstance(b,str):b=b.encode()
  assert len(b)<2000000 and name not in files
  files[name]=b
 def tab(name,rows):
  add(name+'.csv',pd.DataFrame(rows).to_csv(index=False,na_rep='NA'))
 fold=json.loads((D/'splits_final.json').read_text())[0]
 assert sorted(fold['val'])==sorted(V) and len(fold['train'])==27 and set(fold['train']).isdisjoint(V)
 assert json.loads((R/'DATA_MANIFEST.json').read_text())['fold']['train']==fold['train']
 for path,names in [(R,'train77.py official.py pyra.py cem.py windows.csv lock_manifest.csv'),(O,'identities.csv exposure.csv d_supervision.csv train27.csv volume_audit.csv c9_effects.csv replay.csv baseline_val.csv historic_bc.csv protocol.yaml score.py infer2.py'),(D.parent.parent/'R2','control9.py critical_v2.py'),(Path('rescue20/bcd10k_me2_cem'),'train.py'),(Path('rescue20/bcd10k'),'labels.py decode.py predict.py')]:
  for n in names.split():
   b=(path/n).read_bytes()
   registry.append(dict(file=n,sha=sha(b),bytes=len(b)))
   if b'/opt/\x64ata/' not in b:add(('state/' if n.endswith('.py') else 'diagnostics/')+n,b)
 out=[];cov=[];cond=[];diags=[];checked=[];errors=[]
 for k in V:
  for m in M:
   q=O/(m+'_'+k);ready=q/'READY'
   if ready.exists():
    j=json.loads(ready.read_text());assert (j['case'],j['model'])==(k,m)
   v=O/'conditionsA'/(q.name+'.json')
   if v.exists():cond.append(json.loads(v.read_text()))
   n=t=0
   for a in P+(T if k in ['me2-stem_val01','me2-beta_val01'] else []):
    f=q/(a+'.json')
    if not f.is_file():continue
    data=json.loads(f.read_text())
    assert len(data)==2 and ready.exists()
    for i,row in enumerate(data):
     assert (row['model'],row['case'],row['path'],row['volume'])==(m,k,a,['V0','V15'][i])
     for col in 'Dice IoU PQ referencePQ RQ mSA F150 F175 TP FP FN'.split():assert math.isfinite(row[col])
     assert (row['SQ'] is None)==(row['TP']==0)
     assert abs(row['PQ']-row['referencePQ'])<1e-9
     if a in P:n+=1;out.append(row)
     else:t+=1;diags.append(row)
    z=O/'mapsA'/q.name/f.name
    if z.is_file():
     mapped=json.loads(z.read_text())
     for i,y in enumerate(mapped):
      assert all(y[c]==data[i][c] for c in ('TP','FP','FN','PQ'))
      checked.append({c:y[c] for c in ('model','case','path','volume','marker_hash','support_hash','reassigned','preserved_support')})
   cov.append(dict(model=m,case=k,ready=int(ready.exists()),base=n,T=t,scored=int((q/'SCORED').is_file())))
 tab('diagnostics/coverage',cov);tab('diagnostics/D_gate',cond)
 df=pd.DataFrame(out+diags)
 ix=['model','case','path','volume']
 assert not df.duplicated(ix).any()
 old=pd.read_csv(O/'fair_decode.csv')
 assert old.case.isin(V).all() and not old.duplicated(ix).any()
 cmp=old.merge(df,on=ix)
 assert (cmp.PQ_x-cmp.PQ_y).abs().max()<1e-9
 paired=[]
 for (m,k,v),g in df.groupby(['model','case','volume']):
  d0=g.set_index('path')
  if not set(T+P)<=set(d0.index):continue
  aa,ab,ba,bb,bc=[float(d0.at[n,'PQ']) for n in ['BCD',*T,'P1-EDT']]
  hashes={h['path']:(h['marker_hash'],h['support_hash']) for h in checked if (h['model'],h['case'],h['volume'])==(m,k,v)}
  verified=set(['BCD',*T])<=set(hashes) and hashes['BCD']==hashes['T01'] and hashes['T10']==hashes['T11']
  paired.append(dict(model=m,case=k,volume=v,marker_verified=verified,pred_marker=d0.at['BCD','after'],edt_marker=d0.at['T10','after'],T00_01=aa-ab,T10_11=ba-bb,T00_10=aa-ba,T01_11=ab-bb,interaction=aa-ab-ba+bb,T11_minus_P1=bb-bc,deltaTP=d0.at['T11','TP']-d0.at['P1-EDT','TP']))
 tab('scores/T_pairs',paired);tab('scores/base',out);tab('scores/extra',diags)
 if checked:tab('scores/verified',checked)
 for name in ['evaluation/reference_metrics.py','evaluation/evaluate_case.py']:
  with zipfile.ZipFile(D/'metadata.zip') as z:b=z.read(name)
  registry.append(dict(file=name,sha=sha(b),bytes=len(b)))
 h=Path('../../routeA_3dflow_20261215/topology.py').read_bytes()
 registry.append(dict(file='topology.py',sha=sha(h),bytes=len(h)))
 add('state/build.py',Path(__file__).read_bytes())
 add('state/distance.py',(W/'state/distance.py').read_bytes())
 tab('registry',registry)
 print('forward',sum(i['ready'] for i in cov),'base',len(out),'extra',len(diags),'map',len(checked),'overlap',len(cmp),'keys',len(files))
 for k in V:
  t=df[(df.case==k)&(df.path=='P1-EDT')]
  if len(t):print(k,t.pivot(index='model',columns='volume',values='PQ').round(5).to_dict())
 print(df[df.path=='BCD'][['model','case','volume','PQ','TP','FP','FN']].round(5).to_string(index=False))
 print('opt', [v['file'] for v in registry if not any(k.endswith('/'+v['file']) for k in files)])
 return files
def publish(files):
 dest=W/'state'/'receipts.json'
 if dest.exists():
  assert all(sha((W/k).read_bytes())==v for k,v in json.loads(dest.read_text()).items())
  return
 for n,b in files.items():
  p=W/n
  if p.exists():assert sha(p.read_bytes())==sha(b);continue
  tmp=p.with_suffix('.part');tmp.write_bytes(b);tmp.replace(p)
 a={k:sha(b) for k,b in files.items()}
 assert all(sha((W/k).read_bytes())==v for k,v in a.items())
 tmp=dest.with_suffix('.part');tmp.write_text(json.dumps(a,indent=1));tmp.replace(dest)
if __name__=='__main__':
 files=run()
 if os.environ.get('PUBLISH')=='yes':
  add_review=(W/'REVIEW.md').read_bytes()
  files['REVIEW.md']=add_review
  publish(files)
