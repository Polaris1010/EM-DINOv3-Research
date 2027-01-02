from core import *
from statistics import mean
from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from zipfile import ZipFile
d=B.parents[7]/'mv4_official_mitonet_20261014/assets';w=d/'empanada_dl-0.1.7-py3-none-any.whl';z=ZipFile(w)
def src(n):return z.read('empanada/'+n+'.py').decode()

assert sha(w)=='405518287dbf9f41d1d7c1b092a16feb4d87d995c1b4a9c3ec38d3f9b37532d4'
import hashlib
a=d/'MitoNet_v1.pth'
assert hashlib.md5(a.read_bytes()).hexdigest()=='b56fce28d877a3c35b7ca970cec73bc9'
code=src('inference/matcher')
assert 'linear_sum_assignment(iou_matrix, maximize=True)' in code and 'tp + 1e-5' in src('evaluation/panoptic_metrics')
save('f3/wheel.json',dict(wheel=w.name,hash=sha(w),weight=sha(a),md5='b56fce28d877a3c35b7ca970cec73bc9',release='https://zenodo.org/records/6861565',lines={n:{str(i):l for i,l in enumerate(src(n).splitlines(),1) if any(s in l for s in ['rle_matcher(','iou_thr=0.5','linear_sum_assignment(iou_matrix','iou_mask =','tp + 1e-5','tp / (tp + fp','matched_ious >=','return sq * rq'])} for n in ['evaluation/evaluator','inference/matcher','evaluation/panoptic_metrics','evaluation/instance_metrics']}))
# Reimplement wheel matcher using identical integer overlaps, omitting RLE/box screening
out=[]
def test(r):
 e=read(R/'tem/scored'/r['model']/(r['case']+'.json'))[0]['evidence']
 g,p=dict(e['g']),dict(e['p'])
 G,P={x:i for i,x in enumerate(g)},{x:i for i,x in enumerate(p)}
 n,m=len(G),len(P)
 A=np.zeros((n,m),'d')
 for i,j,h in e['h']:A[G[i],P[j]]=h/(g[i]+p[j]-h)
 assert n==int(r['GT']) and m==int(r['pred']) and n+m>0
 def match(cost):return A[linear_sum_assignment(cost,maximize=True)]
 v=match(A);L=float(r['PQ'])
 def pq(x):return sum(x[x>=.5])*2/(m+n)
 k=int((v>=.5).sum())
 w=pq(v)*k/(k+1e-5)
 used=set();seen=set();gv=[]
 for i,j in sorted(zip(*np.where(A>=.5)),key=lambda ij:(-A[ij],*ij)):
  if i not in used and j not in seen:used.add(i);seen.add(j);gv.append(A[i,j])
 z=dict(model=r['model'],case=r['case'],L=L,maxsum=pq(v),greedy=pq(np.array(gv)),maxcard=pq(match(A+(A>=.5)*(n+m+1))),strict=float(r['strict']),epsilon_only=L*int(r['TP'])/(int(r['TP'])+1e-5),wheel=w,sensitivity_pp=(w-L)*100,status='DIAGNOSTIC APPROX publication revision unknown')
 for t in (50,75):
  tp=int((v>=t/100).sum())
  z['ap'+str(t)]=tp/(n+m-tp);z['f1_'+str(t)]=2*tp/(n+m)
 return z
for r in tab('f3/per_image.csv'):
 if r['model'].startswith('MitoNet-'):out.append(test(r))
write('f3/m5_diagnostic.csv',out)
for arm in ('MitoNet-ZS','MitoNet-FT'):
 rows=[r for r in out if r['model']==arm];assert len(rows)==100
 print(arm,{k:round(mean(r[k] for r in rows),9) for k in rows[0] if k not in ('case','model','status')})
 print('top',[(r['case'],round(r['sensitivity_pp'],6)) for r in sorted(rows,key=lambda r:-abs(r['sensitivity_pp']))[:5]])
v=tab('f3/per_volume.csv');m=tab('f3/slice_comparison.csv')
print('max',max(abs(float(x['M0'])-float(x['M1'])) for x in m))
print('empties',sum(int(x['empty']) for x in m))
b=tab('f3/pq_dimension.csv')
for k in sorted(set((q['model'].split('-')[0] if q['view']!='native' else q['model'],q['view']) for q in b)):
 g=[q for q in b if (q['model'].split('-')[0] if q['view']!='native' else q['model'],q['view'])==k]
 print(k,*(round(mean(float(q[f]) for q in g),6) for f in ['M0','M3']))
print(tab(R/'metrics/per_case.csv')[0].keys())
print([x['model'] for x in tab(R/'metrics/per_case.csv') if x['case']=='fly_brain' and x['view']=='native'])

