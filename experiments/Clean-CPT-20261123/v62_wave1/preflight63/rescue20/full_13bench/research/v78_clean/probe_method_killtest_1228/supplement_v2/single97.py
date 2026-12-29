from interfaces_cpu import *
import fcntl,sys,subprocess
uid='GPU-5a68cc29-a13a-bf90-858e-079e14de807a'
def check(cmd):return subprocess.check_output(['nvidia-smi','-i','3','--query-'+cmd,'--format=csv,noheader,nounits'],text=True).strip()
def idle():
 assert check('gpu=uuid')==uid
 assert int(check('gpu=memory.free'))>23500 and not check('compute-apps=pid')
idle()
mutex=(W/'only_one_gpu.lock').open('a')
fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
old=(W.parents[2]/'v77_official_me2_cem/GPU-18abc488-5878-48dd-09e6-cfd45d25940e.lck').open('r')
fcntl.flock(old,fcntl.LOCK_EX|fcntl.LOCK_NB)
lock=(W.parents[2]/'v77_official_me2_cem/GPU-5a68cc29-a13a-bf90-858e-079e14de807a.lck').open('r')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
idle()
os.environ['CUDA_VISIBLE_DEVICES']=uid
print(uid,os.getpid())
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

del vit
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

