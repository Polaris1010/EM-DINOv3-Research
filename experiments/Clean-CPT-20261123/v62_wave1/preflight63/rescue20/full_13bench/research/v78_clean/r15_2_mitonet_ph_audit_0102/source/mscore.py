from dat152 import *
from independent import *
from scipy.optimize import linear_sum_assignment
import tifffile,traceback
assert not os.environ['CUDA_VISIBLE_DEVICES']
S=X/'scores';S.mkdir(exist_ok=True)
def wheel(g,p,h):
 if not h:return 0.
 m={a:l for l,a in enumerate(sorted(g))};n={b:l for l,b in enumerate(sorted(p))}
 # Componentwise LAP on positive-overlap graph to avoid a dense Cartesian product.
 from scipy.sparse.csgraph import connected_components
 r,c=zip(*[(m[i],len(g)+n[j]) for i,j in h]);w=len(g)+len(p)
 _,cc=connected_components(csr_matrix((np.ones(len(r)),(r,c)),shape=(w,w)),directed=False)
 e=defaultdict(list)
 for (i,j),v in h.items():e[cc[m[i]]].append((i,j,v/(g[i]+p[j]-v)))
 t=0;s=0.
 for a in e.values():
  b={k:l for l,k in enumerate(sorted({i for i,j,v in a}))};d={k:l for l,k in enumerate(sorted({j for i,j,v in a}))}
  q=np.zeros((len(b),len(d)))
  for i,j,v in a:q[b[i],d[j]]=v
  u=q[linear_sum_assignment(q,maximize=True)];u=u[u>=.5];s+=float(u.sum());t+=len(u)
 return 2*s*t/w/(t+1e-5)
def inputs(mode,k):
 path=X/'pred'/mode/(k+'.npy');v=read(path.with_suffix('.json'))
 assert v['case']==k and v['mode']==mode and sha(path)==v['hash']
 pr=np.load(path,mmap_mode='r')
 if mode[0]=='T':
  r=next(r for r in tm if r['image_id']==k)
  assert sha(r['label'])==r['gt_sha'];y=tifffile.imread(r['label']);mask=None
 else:
  y=load(k,'instances');mask=load(k,'mask');mask=mask>0 if mask is not None else None
 assert pr.shape==y.shape and min(pr.min(),y.min())>=0
 return v,pr,y,mask
def calc(mode,k,dest):
 v,pr,y,mask=inputs(mode,k)
 if pr.ndim==2:g,p,h=acc(y[None],pr[None],None)
 else:g,p,h=acc(y,pr,mask)
 z,e=stat(g,p,h)
 z.update(case=k,mode=mode,wheel_approx=wheel(g,p,h),AP50=z['SA50'],AP75=z['SA75'],gt_cnt=len(g),pred_cnt=len(p),hash=v['hash'],seconds=v['seconds'])
 if mode=='T0':
  p0=R/'pred/tem_MitoNet-ZS'/(k+'.npy')
  if p0.exists():z['same_T0']=bool(np.array_equal(np.load(p0).squeeze(),pr))
 if k in beta:
  from beta152 import analyze
  analyze(k,mode,y,mask,pr,v,z)
 save(dest,dict(metrics=z,counts=e))
 if not mode.startswith('T'):print(mode,k,z['pred'],z['IoU'],z['PQ'])
def jobs():
 for mode,k in read('audit/inference_plan.json')['order']:
  for t in ([r['image_id'] for r in tm] if k=='tem' else [k]):
   yield mode,t,S/(mode+'_'+t+'.json')
if __name__=='__main__':
 for mode,k,dest in jobs():
  if dest.exists() or not (X/'pred'/mode/(k+'.json')).exists():continue
  try:
   assert budget()['safe']>42
   calc(mode,k,dest)
  except Exception:
   traceback.print_exc();print('error',mode,k);break
 print(Counter(m for m,k,f in jobs() if f.exists()))
