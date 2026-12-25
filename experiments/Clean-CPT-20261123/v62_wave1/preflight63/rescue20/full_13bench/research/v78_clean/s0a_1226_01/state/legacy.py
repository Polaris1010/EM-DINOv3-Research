from build import *
import itertools
def archive():
 s=D.parent.parent/'R2'
 vols=['jiang25_vol2','muller21_high_c1']
 names=['all_d46','d7_decomposition','d7_scores','d8_identity','d8_transitions','identity_losses','paired_previous','r2_initial_hashes','stability_2000','stability_6000','stability_10000']
 names+=['states_'+v for v in vols]+[f'{v}_{i}_{n}' for v,i,n in itertools.product(vols,range(4),['G_2','W_0','W_1','W_2'])]
 entries=[n+'.csv' for n in names]+[f'{m}_{t}_{v}_{a}.json' for m,t,v,a in itertools.product(['S7','G3','G5','C7','C8','C9'],[2000,10000],vols,['raw','border'])]
 entries+='audit.py c6.py clusters.py controls.py critical.py d7.py d8.py d9.py effects.py effects_r.py fast2.py iv.py paired8.py pick.py proxy.py proxy_v2.py replay.py score.py size_audit.py snapshot.py stability.py val_input2.py val_input.py'.split()
 dest=W/'diagnostics/legacy_R2';dest.mkdir(exist_ok=True)
 out={}
 for n in entries:
  p=s/n
  if not p.is_file():continue
  b=p.read_bytes()
  if n.endswith('.csv'):
   df=pd.read_csv(io.BytesIO(b))
   if 'volume' in df:df=df[df.volume.isin(vols)];b=df.to_csv(index=False).encode()
   if not len(df):continue
  if n.endswith('.json'):json.loads(b)
  if len(b)>=2000000 or b'/opt/\x64ata/' in b or (not n.endswith('.py') and any(s in b for s in [b'_test',b'salivary_gland',b'c_elegans'])):
   print('exclude',n,len(b));continue
  out['diagnostics/legacy_R2/'+n]=b
 return out
if __name__=='__main__':
 f=run();f.update(archive())
 f['REVIEW.md']=(W/'REVIEW.md').read_bytes()
 f['state/legacy.py']=Path(__file__).read_bytes()
 print('total',len(f))
 publish(f)

