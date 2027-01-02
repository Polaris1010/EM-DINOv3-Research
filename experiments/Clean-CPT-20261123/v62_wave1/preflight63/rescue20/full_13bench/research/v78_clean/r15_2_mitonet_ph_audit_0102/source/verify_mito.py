from summarize import *
from PIL import Image
from scipy.optimize import linear_sum_assignment as lap
from math import fsum
def sensitivity(m,k,f):
 raw=read(f);e=raw['counts'];v=raw['metrics']
 g,p=dict(e['g']),dict(e['p']);n=len(g)+len(p)
 mat=np.zeros((len(g),len(p)),np.float64)
 G={i:t for t,i in enumerate(g)};P={i:t for t,i in enumerate(p)}
 for i,j,x in e['h']:mat[G[i],P[j]]=x/(g[i]+p[j]-x)
 def hung(u):return mat[lap(u,maximize=True)]
 def score(x):return fsum(t for t in x if t>=.5)*2/n
 mv=hung(mat);ms=score(mv);mc=score(hung(mat+(n+1)*(mat>=.5)))
 usedgt=set();usedpr=set();mi=[]
 for i,j in sorted(zip(*np.where(mat>=.5)),key=lambda v:(-mat[v],v)):
  if i in usedgt or j in usedpr:continue
  usedgt.add(i);usedpr.add(j);mi.append(mat[i,j])
 q=v['PQ'];tp=v['TP'];t=int((mv>=.5).sum())
 z=dict(mode=m,case=k,local=q,maxsum=ms,maxcard=mc,greedy=score(mi),strict=score(mv[mv>.5]),epsilon_only=q*tp/(tp+1e-5),wheel=ms*t/(t+1e-5))
 assert abs(z['wheel']-v['wheel_approx'])<1e-10
 return z
assert not missing,missing
au=tab('audit/recount.csv')
assert len(au)==412
indexed={(r['mode'],r['case']):r for r in au}
assert set(indexed)==set(items)
allchecks=[]
for m,k,f in expected:
 t=indexed[m,k]
 assert sha(f)==t['raw_json'] and t['sha']==items[m,k]['hash']
 assert float(t['delta_max'])<1e-10
for r in rec:
 i=r['case'];s=r['metric'];model='T1' if i=='TEM' else 'C2' if i=='c_elegans' else 'STAR'
 z=[float(a[s]) for a in au if a['mode']==model and (i=='TEM' or a['case']==i)]
 assert len(z)==(100 if i=='TEM' else 1)
 e=abs(fsum(z)/len(z)-r['PaperSpec'])
 allchecks.append(dict(metric=s,case=i,delta=e))
assert len(allchecks)==42 and max(z['delta'] for z in allchecks)<1e-10
write('audit/42_recomputed.csv',allchecks)
for r in tem:
 q=[a for a in au if r['mode']==a['mode']]
 assert len(q)==100
 for s in keys+['mSA','pred','GT']:
  assert abs(fsum(float(a[s]) for a in q)/100-r[dict(pred='pred_cnt',GT='gt_cnt').get(s,s)])<1e-10
assert all(r['max_diff']<1e-10 and r.get('partition_equal',True) for r in compare)
assert len(compare)==101
sig=[sensitivity(*t) for t in expected]
write('audit/matcher_replay.csv',sig)
checks=[]
for d in gaps[:2]:
 z=[r for r in sig if r['mode'] in (('T1',) if d['dataset']=='TEM-100' else ('C2','STAR'))]
 for k in ('maxsum','greedy','maxcard','strict','epsilon_only','wheel'):
  effect=100*fsum(r[k]-r['local'] for r in z)/len(z)
  checks.append(dict(dataset=d['dataset'],matcher=k,effect_pp=effect,residual_pp=d['gap_pp']-d['protocol_pp']-effect))
write('audit/matcher_PaperSpec.csv',checks)
overlay=[]
for q in beta_rows:
 if not q.get('images'):continue
 for r in q['images']:
  path=Path('beta_overlays')/r['path']
  with Image.open(path) as x:x.verify()
  im=np.array(Image.open(path).convert('RGB'),dtype=int)
  red=int(((im[:,:,0]-im[:,:,1])>45).sum());green=int(((im[:,:,1]-im[:,:,0])>45).sum())
  assert green and (red>0)==(r['pred']>0)
  overlay.append(dict(**r,red=red,green=green,hash=sha(path)))
assert len(overlay)==9 and len(tab('audit/beta_transforms.csv'))==144
write('audit/overlays.csv',overlay)
for q in beta_rows:
 print(q['metrics']['case'],q['metrics']['mode'],q['metrics']['pred'],q['metrics']['IoU'])
print('Mito 412',max(float(q['delta_max']) for q in au),'cells 42',max(q['delta'] for q in allchecks))
for r in gaps[:2]:print(r)
save('audit/s6_mito.json',dict(images=400,volumes=12,overlays=9,partition_match_T0=100,max_abs=max(float(q['delta_max']) for q in au),max_table_abs=max(q['delta'] for q in allchecks),anchor_max_abs=max(r['max_diff'] for r in compare),status='PASS'))
