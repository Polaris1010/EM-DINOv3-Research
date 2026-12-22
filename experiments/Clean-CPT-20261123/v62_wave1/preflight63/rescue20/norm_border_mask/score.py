from inputs import out,D,src,data,bbox
import sys,json,numpy as np,csv,math,time
from scipy import ndimage as nd
from skimage.measure import label
from skimage.segmentation import watershed
from collections import Counter
sys.path.insert(0,str(src/'frontier_baselines_20261202/experiments/Clean-CPT-20261123/context_and_3d_pp_20261203'))
from topology import VolumeScore
from pathlib import Path
def write(path,r):
 tmp=path.with_suffix('.part')
 tmp.write_text(json.dumps(r,default=float));tmp.rename(path)
def contact(ids,gt,p,b,seeds,ms):
 # Every GT face counted once, collect both endpoints. Only true different-ID contacts inside one prediction.
 records=[]; touched=set()
 for z in range(0,len(ids),12):
  end=min(z+12,len(ids));s=slice(z,end+1)
  a=ids[s];t=gt[s]
  for ax in range(3):
   left=[slice(0,end-z),slice(None),slice(None)];right=left.copy()
   left[ax]=slice(None,-1);right[ax]=slice(1,None)
   l=tuple(left);r=tuple(right)
   q=(t[l]!=0)&(t[r]!=0)&(t[l]!=t[r])&(a[l]!=0)&(a[l]==a[r])
   if not q.any():continue
   for v in np.unique(a[l][q]):touched.add(int(v))
   for h in [l,r]:
    records.append(np.stack([a[h][q],p[s][h][q],b[s][h][q],seeds[s][h][q]],axis=1))
 print('contact',len(touched),'merge',len(ms),flush=True)
 assert touched<=ms
 def agg(x):
  if not len(x):return dict(endpoints=0)
  i,p1,b1,se=x.T
  return dict(endpoints=len(i),b_mean=b1.mean(),b50=np.median(b1),b90=np.percentile(b1,90),b99=np.percentile(b1,99),bmax=b1.max(),b_ge05=(b1>=.5).mean(),p50=np.median(p1),p_gt095=(p1>.95).mean(),seed_frac=(se>0).mean())
 x=np.concatenate(records) if records else np.empty((0,4))
 summ=dict(merge=len(ms),direct=len(touched),other=len(ms)-len(touched),**agg(x))
 # compare with same-ID internal neighbors
 pp=[];bb=[]
 for z in range(0,len(ids),12):
  s=slice(z,z+12);a=ids[s];t=gt[s]
  m=np.isin(a,list(touched))&(t>0)&(nd.minimum_filter(t,size=(1,3,3))==nd.maximum_filter(t,size=(1,3,3)))
  bb.append(b[s][m]);pp.append(p[s][m])
 if touched:
  bb=np.concatenate(bb);pp=np.concatenate(pp)
  summ.update(interior_n=len(bb),interior_b50=np.median(bb),interior_b90=np.percentile(bb,90),interior_p50=np.median(pp))
 return summ,[dict(id=i,**agg(x[x[:,0]==i])) for i in sorted(touched)]
def run(name,key,tag):
 dest=out/(name+'_'+key+'_'+tag)
 old=tag=='clean_orig'
 dest.mkdir(exist_ok=True)
 if (dest/'score.json').exists():return
 if old:
  root=D/'rescue20'
  prob=root/'full10k_three_tracks/internal'/f'{name}_10000_{key}' if name.startswith('N2') else root/'post21'/('FG1_CleanC0_100k_10k_at6k_'+key)
 else:
  prob=dest
  assert (dest/'READY').exists()
 if tag=='external_mask':
  assert json.load(open(out/'gate.json'))['pass']
  import tifffile
  rr=next(x for x in json.load(open(src/'mb1_official_benchmark_20261015/MB1_benchmark_manifest.json'))['entries'] if x['id']==key)
  gt=tifffile.imread(rr['label_path'],maxworkers=1)
  sp=next(x['spacing_zyx_nm'] for x in json.load(open(D.parents[1]/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json')) if x['volume_id']==key)
 else:
  g=data(key);gt=g['mito'][:];sp=g.attrs.asdict()['mitoverse']['voxel_nm']
 p,b=[np.load(prob/(n+'.npy'),mmap_mode='r') for n in ('fg','edge')]
 assert p.shape==b.shape==gt.shape
 lock=json.load(open(D/'rescue20/mve_three_tracks/lock.json'))
 assert (lock['fg'],lock['seed'],lock['nm3'])==(.6,.95,15000000)
 def drop(x,n):
  counts=np.zeros(x.max()+1,'int64')
  for a in x:counts+=np.bincount(a.ravel(),minlength=len(counts))
  for a in x:a[counts[a]<n]=0
 print('seed',p.shape,flush=True)
 seeds=label((p>.95)&(b<.5)).astype(np.int32);drop(seeds,20)
 print('watershed',seeds.max(),flush=True)
 ids=watershed(-p.astype(np.float64),seeds,mask=p>.6)
 drop(ids,64);ids=label(ids,connectivity=1)
 drop(ids,math.ceil(15000000/np.prod(sp)))
 def evaluate(mask):
  s=VolumeScore()
  for z in range(len(gt)):s.add(gt[z],ids[z],None if mask is None else mask[z])
  m=s.result()
  merges={int(i) for i,t in Counter(j for _,j in s.overlaps).items() if t>=2}
  return dict(Dice=m['Dice3D'],PQ=m['PQ3D'],merge=len(merges),pred=len(s.pred),GT=len(s.gt)),merges
 res=dict(model=name,volume=key,tag=tag)
 if old or tag.startswith('clean') or tag=='external_mask':
  res['full'],ms=evaluate(None)
  print('full',res['full'])
 if tag!='external_mask':
  region=np.zeros(gt.shape,bool);region[tuple(slice(*x) for x in bbox(key)['bbox_used_for_cropping'])]=np.load(out/(key+'_support.npy'))
  res['support'],_=evaluate(region)
  del region
 if old and name.startswith('N2'):
  ref=next(x for x in csv.DictReader(open(prob/'metrics.csv')) if float(x['filter_nm3'])==15000000)
  assert abs(float(ref['PQ3D'])-res['full']['PQ'])<1e-9 and int(ref['Merge'])==len(ms)
  res['contacts'],rows=contact(ids,gt,p,b,seeds,ms)
  if rows:
   with open(dest/'interfaces.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
 print(res)
 write(dest/'score.json',res)
if __name__=='__main__':run(*sys.argv[1:])
