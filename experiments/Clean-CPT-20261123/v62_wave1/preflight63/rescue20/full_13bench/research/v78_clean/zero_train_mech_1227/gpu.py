from core import *
def claim(i):
 global lock,uid
 uid,free=subprocess.check_output(['nvidia-smi','-i',str(i),'--query-gpu=uuid,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(', ')
 assert uid in [x['uuid'] for x in csv.DictReader((U/'GPU_MAP.csv').open()) if x['host']==host() and x['index']==str(i)]
 lock=(R.parent/(uid+'.lck')).open('r')
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert int(free)>17000 and not subprocess.check_output(['nvidia-smi','-i',uid,'--query-compute-apps=pid','--format=csv,noheader']).strip()
 os.environ['CUDA_VISIBLE_DEVICES']=uid
 print(time.ctime(),os.getpid(),uid)
def init():
 global torch,rf
 sys.path.insert(0,os.getcwd())
 import real_fusion as rf,torch
 sys.path.append(str(rf.B/'frontier_baselines_20261202/envs/nnunet/lib/python3.11/site-packages'))
 torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.78)
def model(m):
 cnn=rf.base();cnn.decoder.deep_supervision=False
 dest=U/'cache'/('loader'+str(os.getpid()));dest.mkdir(exist_ok=True)
 net=rf.RealGeometry(cnn,rf.load_enc('P0' if m=='P' else 'Clean-C0_100k',dest))
 state=torch.load(ck(m),weights_only=False,map_location='cpu',mmap=True)
 net.load_state_dict(state['network_weights'],strict=True)
 return net.requires_grad_(False).eval()
def patch(k,frac):
 v=img(k)
 x=v[tuple(slice(int(max(n-q,0)*frac),int(max(n-q,0)*frac)+q) for n,q in zip(v.shape,[80,160,192]))]
 return np.pad(x,[(a//2,a-a//2) for a in np.array([80,160,192])-x.shape])
