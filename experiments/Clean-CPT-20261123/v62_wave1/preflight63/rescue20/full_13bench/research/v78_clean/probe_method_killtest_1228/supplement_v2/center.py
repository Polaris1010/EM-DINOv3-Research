from official import *
O=Path(os.environ['orig'])
W=O/'supplement_v2'
assert W.resolve()==Path.cwd().resolve() and W==Path(os.environ['w'])
def save(name,rows):
 with (W/name).open('x',newline='') as h:
  u=csv.DictWriter(h,fieldnames=list(rows[0]));u.writeheader();u.writerows(rows)
def raw(c):
 assert c in V
 return np.ascontiguousarray(np.asarray(nib.load(dev/Path(cases[c]['image']).name).dataobj).T)

import fcntl,sys,subprocess
uid='GPU-18abc488-5878-48dd-09e6-cfd45d25940e'
lock=(W.parents[2]/'v77_official_me2_cem'/(uid+'.lck')).open('r')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def check(cmd):return subprocess.check_output(['nvidia-smi','-i',uid,'--query-'+cmd,'--format=csv,noheader,nounits'],text=True).strip()
assert int(check('gpu=memory.free'))>21000 and not check('compute-apps=pid')
os.environ['CUDA_VISIBLE_DEVICES']=uid
print(time.ctime(),os.getpid(),uid)
sys.path.insert(0,os.environ["pf"])
sys.path.insert(0,os.getcwd())
import real_fusion as rf,torch
sys.path.append(str(rf.B/'frontier_baselines_20261202/envs/nnunet/lib/python3.11/site-packages'))
torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.78)
vit=rf.load_enc('Clean-C0_100k',W).cuda().eval()
assert not any(x.requires_grad for x in vit.parameters())
@torch.inference_mode()
def extract(c):
 f=W/(c+'.vit.npy');O=Path(os.environ['orig'])
 if (O/f.name).exists():return
 if f.exists() or not (O/(c+'.ready')).exists():return
 a=np.load(O/(c+'.npy'),mmap_mode='r')
 ii,kind,tt,loc,num=np.load(O/(c+'.spec.npz'))['weights'].T
 r=np.zeros((ii.max()+1,2,1024),'d');z=np.zeros(r.shape[:2])
 for k in range(0,len(a),32):
  x=torch.from_numpy(a[k:k+32].astype('f')).cuda()[:,None].repeat(1,3,1,1)
  h=(tt>=k)&(tt<k+len(x))
  with torch.autocast('cuda',dtype=torch.bfloat16):
   tok=vit.get_intermediate_layers(x,n=[23])[0]
  assert tok.shape[1:]==(256,1024)
  v=tok[tt[h]-k,loc[h]].float().cpu().numpy()
  np.add.at(r,(ii[h],kind[h]),v*num[h,None]);np.add.at(z,(ii[h],kind[h]),num[h])
 r/=np.maximum(z[:,:,None],1)
 assert (z[:,0]>0).all() and np.isfinite(r).all()
 r[:,1]=np.where(z[:,1,None]>0,r[:,0]-r[:,1],0)
 np.save(f,r.reshape(len(r),-1).astype('f'))
 print(time.ctime(),c,len(a),len(r),torch.cuda.max_memory_allocated())
for c in V:extract(c)

