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
@torch.inference_mode()
def extract(c,back):
 f=W/(c+'.'+back+'.npy')
 if f.exists() or not (W/(c+'.ready')).exists():return
 a=np.load(W/(c+'.npy'),mmap_mode='r')
 ii,rank,kind,tt,loc,num=np.load(W/(c+'.spec.npz'))['weights'].T
 r=np.zeros((ii.max()+1,3,2,4,1024),'f');z=np.zeros(r.shape[:3],'f')
 for k in range(0,len(a),32):
  x=torch.from_numpy(a[k:k+32].astype('f')).cuda()[:,None].repeat(1,3,1,1)
  h=(tt>=k)&(tt<k+len(x))
  with torch.autocast('cuda',dtype=torch.bfloat16):
   tok=vit.get_intermediate_layers(x,n=[5,11,17,23])
  v=torch.stack([t[tt[h]-k,loc[h]] for t in tok],1).float().cpu().numpy()
  np.add.at(r,(ii[h],rank[h],kind[h]),v*num[h,None,None]);np.add.at(z,(ii[h],rank[h],kind[h]),num[h])
 r/=np.maximum(z[:,:,:,None,None],1)
 assert (z[:,0,0]>0).all() and np.isfinite(r).all()
 r[:,:,1]=np.where(z[:,:,1,None,None]>0,r[:,:,0]-r[:,:,1],0)
 mix=(r*z[:,:,0,None,None,None]).sum(1)/z[:,:,0].sum(1)[:,None,None,None]
 out=np.stack([r[:,0],mix],1).transpose(0,1,3,2,4).reshape(len(r),2,4,2048)
 with f.open('xb') as fd:np.save(fd,out)
 print(time.ctime(),back,c,len(a),len(r),torch.cuda.max_memory_allocated())
for back in ['Clean','P0']:
 vit=rf.load_enc('P0' if back=='P0' else 'Clean-C0_100k',W).cuda().eval()
 assert not any(x.requires_grad for x in vit.parameters())
 for c in V:extract(c,back)
 del vit

