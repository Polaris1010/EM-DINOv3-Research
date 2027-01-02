from core import *
import numpy as np
from scipy.optimize import linear_sum_assignment
from statistics import mean
from collections import defaultdict
import zipfile
f=B.parent/'v76/ME2_official_dev_23_11/v24576012/metadata.zip'
assert sha(f)=='053297939716875bab33961696c2504f10ed5f0a314a1daac07d6c238847c14a'
with zipfile.ZipFile(f) as z:s=z.read('evaluation/reference_metrics.py').decode()

assert not os.environ.get('CUDA_VISIBLE_DEVICES')
sig=hashlib.sha256(s.encode()).hexdigest()
assert sig=='d5f826c495567239d64c89d84093b0d5a74bac70c2106b664b9e716215b1042b'
body=s[s.index('    matches: list[tuple'):s.index('def mitoem2_evaluation_metrics')]
exec('def original(target_areas,prediction_areas,prediction_base,intersections,matching,iou_threshold=.5):\n'+body)
def areas(d):
 t=np.zeros(max(d,default=0)+1,dtype='int64')
 for i,v in d.items():t[i]=v
 return t
me={r['case_id']:r['dataset'] for r in tab(R/'audit/release.csv') if r['split']=='test'}
ix={(r['model'],r['case'],r['view']):r for r in tab(R/'metrics/per_case.csv')};rows=[]
for m,k in sorted({key[:2] for key in ix}):
 if m in ['MitoNet-ZS','MitoNet-FT','uSAM2-AIS']:continue
 assert (m,k)!=('uSAM2-APG','me2-pyra_test01')
 p=R/'rows'/(m+'_'+k+'.json')
 for r in read(p)['views']:
  v=r['view'];q=ix[m,k,v];e=r['evidence'];a=areas(dict(e['g']));b=areas(dict(e['p']));base=len(b)
  ih={i*base+j:h for i,j,h in e['h']}
  assert len(ih)==len(e['h']) and len(e['g'])*len(e['p'])<40000000
  overlap=sum(ih.values());iou=overlap/(int(a.sum()+b.sum())-overlap)
  assert abs(float(q['IoU'])-iou)<1e-8
  out=dict(model=m,case=k,view=v,source=me.get(k,k),dataset=q['dataset'],IoU=iou,SA50=q['SA50'],PQ=q['PQ'],nTrue=len(e['g']),nPred=len(e['p']),receipt=sha(p),scorer=sig,scope='DIAGNOSTIC v24576012 reference matcher from integer table')
  for mode in ['hungarian','pyconnectomics']:
   z=original(a,b,base,ih,mode)
   if mode=='pyconnectomics':
    assert z['instance_tp']==int(q['TP']) and abs(z['panoptic_quality']-float(q['PQ']))<1e-8 and abs(z['instance_accuracy']-float(q['SA50']))<1e-8,(m,k,v)
   out.update({mode+'_'+x:z[x] for x in ['instance_tp','instance_fp','instance_fn','instance_accuracy','panoptic_quality']})
  out['tp_delta']=out['hungarian_instance_tp']-int(q['TP']);rows.append(out)
print(len(rows),sum(x['tp_delta']!=0 for x in rows))
assert len(rows)==628
write('f4/release_sensitivity.csv',rows)
out=[]
for m,v in sorted({(r['model'],r['view']) for r in rows}):
 for dataset,n in [('ME2-8',8),('ME2-11',11),('ME2-10',10),('MB-1-3D6',6)]:
  y=defaultdict(list)
  for r in rows:
   if r['model']!=m or r['view']!=v:continue
   if (r['case'] in me)==(dataset=='MB-1-3D6'):continue
   if dataset=='ME2-10' and r['source']=='Pyra':continue
   y[r['source'] if dataset=='ME2-8' else r['case']].append(r)
  full=len(y)==n and (dataset!='ME2-8' or sum(map(len,y.values()))==11)
  out.append(dict(model=m,view=v,dataset=dataset,n=len(y),target=n,**{k:mean(mean(float(w[k]) for w in z) for z in y.values()) if full else None for k in ('IoU','SA50','hungarian_instance_accuracy','PQ','hungarian_panoptic_quality')}))
write('f4/release_by_seed.csv',out)
for d in ['ME2-11','ME2-8','MB-1-3D6']:
 print(d,*[round(mean(r[k] for r in out if r['dataset']==d and r['model'].startswith('IB-') and r['view']=='R7-V0'),7) for k in ['IoU','SA50','hungarian_instance_accuracy','PQ','hungarian_panoptic_quality']])

