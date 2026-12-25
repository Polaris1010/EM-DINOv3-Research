from pathlib import Path
cosdir=Path(__file__).resolve().parent
exec((cosdir/'verify_winner_v2.py').read_text().split("result=wroot/'winner_cos7'")[0])
import decode
outdir=cosdir/'cos7_size_audit'
outdir.mkdir(exist_ok=False)
original=decode.drop
def watch(arr,k):
 stages.append((k,arr.copy()))
 original(arr,k)
 if k==20:stages.append((0,arr.copy()))
decode.drop=watch
def score77(y):
 s=VolumeScore()
 for z,gtz in enumerate(gt):s.add(gtz,y[z],None)
 return collect(s,trial,key)
rows=[]
for entry in validset:
 key=entry['key']
 old=read(cosdir/'winner_cos7'/key/'result.json')
 if old['PQ3D']!=0:continue
 dest=outdir/key
 probs=main(key,dest)
 g=zarr.open_group(str(Path.cwd().parents[4]/'MitoVerse_data'/entry['path']),mode='r')
 gt=np.asarray(g['mito'][:])
 assert probs[0].shape==g['img'].shape==gt.shape==tuple(entry['shape'])
 for f,x in zip(probs[0],g['img']):f[mask2(x)]=0
 stages=[]
 ids,extras=reconstruct(probs,decision['thresholds'],entry['spacing'])
 assert [x[0]for x in stages]==[20,0,old['min_voxels']]
 rawseed,seed,pre=[x[1]for x in stages]
 b,c0,d0,m=decision['thresholds']
 support=probs[0]>m
 def n(y):return int(len(np.unique(y[y>0])))
 row=dict(crop=key.split('crop')[-1],source=entry['source'],ngt=n(gt),gtvox=int((gt>0).sum()),gt_max=int(np.unique(gt[gt>0],return_counts=True)[1].max()),support=int(support.sum()),support_hit=int((support&(gt>0)).sum()),maxB=float(probs[0].max()),seeds=n(rawseed),kept_seeds=n(seed),inmask_seeds=n(seed[support]),minvox=old['min_voxels'])
 for kk,y in [('pre',pre),('post',ids)]:
  met=score77(y)
  if kk=='post':assert all(abs(met[k]-old[k])<1e-8 for k in ('Dice3D','PQ3D','TP','FP','FN'))
  row[kk+'_n']=n(y)
  row[kk+'_vox']=int((y>0).sum())
  row[kk+'_max']=int(np.unique(y[y>0],return_counts=True)[1].max(initial=0))
  row[kk+'_hit']=int(((y>0)&(gt>0)).sum())
  row.update({kk+'_'+k:met[k]for k in ['Dice3D','PQ3D','SQ','RQ','TP','FP','FN']})
 np.savez_compressed(dest/'stages.npz',pre=pre,post=ids,seed=seed,support=support)
 dump(dest/'diag.json',row)
 rows.append(row)
 print('PASS',row['crop'],row['pre_n'],row['post_n'],flush=True)
assert len(rows)==12
with (outdir/'paired.csv').open('x')as f:
 wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
(outdir/'DONE').touch()
