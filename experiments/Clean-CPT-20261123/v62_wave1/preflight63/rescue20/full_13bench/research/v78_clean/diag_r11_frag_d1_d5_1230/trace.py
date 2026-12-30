import os,time,json,csv,sys,traceback,itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import Counter
import numpy as np, cc3d
A=Path(os.environ['out'])
assert os.getenv('CUDA_VISIBLE_DEVICES')==''
cases=sorted(['me2-'+n+'_val01' for n in 'beta jurkat macro mossy podo sperm stem'.split()]+['me2-pyra_val0'+str(i) for i in range(1,5)])
arms=['H','HN','IB']
def inspect_pair(data,sl,model,pair,parents,shape):
 p1,p2=pair
 a=data[model];p=a['p'][sl];s=a['seed'][sl];d=a['d'][sl]
 u,v=parents[p1],parents[p2]
 row=dict(parent1=u,parent2=v)
 if u==v:return dict(row,reason='same_marker_cc6')
 peaks=[]
 for i,(j,w) in enumerate([(p1,u),(p2,v)],1):
  ix=np.flatnonzero((p==j)&(s==w))
  row['local'+str(i)]=len(ix)
  if len(ix):peaks.append(ix[np.argmax(d[ix])])
 if len(peaks)!=2:return dict(row,reason='no_local_marker')
 ix=a['ix'][sl]
 coords=np.array(np.unravel_index(ix,shape))
 row['peak1_zyx'],row['peak2_zyx']=['/'.join(map(str,x)) for x in coords[:,peaks].T]
 coords-=coords.min(1)[:,None]
 shape2=tuple(coords.max(1)+1)
 loc=np.ravel_multi_index(tuple(coords),shape2);dist=np.zeros(shape2,np.uint8)
 def link(mask,conn=26):
  if not mask[peaks].all():return -1
  dist.ravel()[loc]=mask
  q=cc3d.connected_components(dist,connectivity=conn,out_dtype=np.uint32)
  h,j=q.ravel()[loc[peaks]]
  return int(h==j)
 b=a['b'][sl];c=a['c'][sl]
 B=b>.85;C=c<.50;D=d>.25
 row.update(peak1=float(d[peaks[0]]),peak2=float(d[peaks[1]]))
 for key,mask in dict(gt26=np.ones(len(d),bool),FG6=b>.50,B=B,C=C,D=D,BC=B&C,BD=B&D,CD=C&D,BCD=B&C&D).items():
  row['join_'+key]=link(mask,6 if key=='FG6' else 26)
 assert row['join_BCD']==0
 if not row['join_gt26']:reason='gt_disconnected'
 elif not row['join_FG6']:reason='FG6_gap'
 elif row['join_BC'] and not row['join_D']:reason='D_islands'
 elif not row['join_BC'] and row['join_D']:reason='BC_cut'
 elif not row['join_BC'] and not row['join_D']:reason='BC_and_D'
 else:reason='joint_path'
 row['reason']=reason
 if model=='IB':
  for other in ['H','HN']:
   o=data[other];od=o['d'][sl];bc=(o['b'][sl]>.85)&(o['c'][sl]<.50)
   # identical endpoint positions; -1 means endpoint lost, not a broken path
   row[other+'_d1'],row[other+'_d2']=map(float,od[peaks])
   row[other+'_joinD']=link(od>.25)
   row[other+'_joinBCD']=link(bc&(od>.25))
   row[other+'_ibBC_otherD']=link(B&C&(od>.25))
   row[other+'_otherBC_ibD']=link(bc&D)
 return row
def task(key):
 seed,k=key
 name=str(seed)+'_'+k
 dst=A/(name+'.csv')
 if dst.exists():return
 try:
  info={};data={};valid={}
  for m in arms:
   f=A/(m+'-'+name)
   obj=info[m]=json.loads(f.with_suffix('.json').read_text())
   with np.load(f.with_suffix('.npz')) as z:data[m]={x:z[x] for x in z.files}
   assert np.array_equal(data[m]['ix'],data['H']['ix']) and np.array_equal(data[m]['gt'],data['H']['gt'])
   valid[m]={key:set(v['pred']) for key,v in obj['views'].items()}
  gt=data['H']['gt'];g,starts,nums=np.unique(gt,return_index=True,return_counts=True)
  rows=[];seen={}
  for m in arms:
   a=data[m];o=info[m];vol=o['vol']
   for i,x,n in zip(g,starts,nums):
    sl=slice(x,x+n);p=a['p'][sl];s=a['seed'][sl]
    pred,cnt=np.unique(p[p>0],return_counts=True)
    edges=sorted(zip(cnt,pred),key=lambda t:(-t[0],t[1]))
    mk=np.unique(s[s>0]);d=a['d'][sl]
    base=dict(case=k,seed=seed,arm=m,gt=i,n=n,small=int(n<o['K']),nmarker=len(mk),markers='|'.join(map(str,mk)),dmax=float(d.max()),dpass=int((d>.25).sum()),core=int((d>.5).sum()))
    for view,allowed in valid[m].items():
     hit=o['views'][view]['hit'];tp=int(str(i) in hit)
     e=[(w,j) for w,j in edges if j in allowed]
     row=dict(base,view=view,tp=tp,matched=hit.get(str(i),0),pieces=len(e),split=int(len(e)>1),bulk=int(len(e)>1 and 10*e[1][0]>=n),owned=int(sum(10*w>=n and 2*w>vol[j] for w,j in e)>=2),edges='|'.join(str(j)+':'+str(w) for w,j in e))
     if len(e)>1:
      pair=tuple(j for w,j in e[:2])
      for f,(w,j) in enumerate(e[:2],1):
       row['part'+str(f)]=j;row['cover'+str(f)]=w/n;row['purity'+str(f)]=w/vol[j]
      rk=m,int(i),pair
      if rk not in seen:seen[rk]=inspect_pair(data,sl,m,pair,o['parent'],o['shape'])
      row.update(seen[rk])
     else:row['reason']='unsplit'
     rows.append(row)
  for m in arms:
   for view in valid[m]:
    rr=[t for t in rows if t['arm']==m and t['view']==view]
    for c in ['TP','split']:assert sum(t[c.lower()] for t in rr)==info[m]['scores'][view][c]
  with dst.with_suffix('.work').open('w') as f:
   w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(t for r in rows for t in r)));w.writeheader();w.writerows(rows)
  dst.with_suffix('.work').replace(dst)
  print('ok',name,len(g),flush=True)
 except Exception:print('ERROR',name,traceback.format_exc(),flush=True)
if __name__=='__main__':
 with ProcessPoolExecutor(5) as pool:
  todo=list(itertools.product([16,17,15],cases))
  while todo:
   batch=[k for k in todo if all((A/(m+'-'+str(k[0])+'_'+k[1]+'.json')).exists() for m in arms)]
   if batch:
    list(pool.map(task,batch));todo=[k for k in todo if k not in batch];continue
   if (A/'FINISHED_REPLAY').exists():break
   if not Path('/proc/1308063').exists() and not (A/'retry_pid').exists():break
   time.sleep(10)
 print('unavailable',todo)
