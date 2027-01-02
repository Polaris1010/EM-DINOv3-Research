from vol import *
import fcntl,atexit
from scipy import ndimage as ndi
from fwd import setup,model
def dig(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def claim(i):
 assert node=='98' and not os.environ.get('CUDA_VISIBLE_DEVICES') and not os.getenv('EM_STAGE2_RMS_CAP')
 assert not shutil.which('squeue') and not shutil.which('pbsnodes')
 def ready():
  gpu=cards()[i];assert not gpu['pid'] and gpu['total']-gpu['free']<400 and gpu['util']<5 and budget()['safe']>45 and budget()['free']>500
  assert '4090' in gpu['name'] and gpu['uuid']==read(X/'resources/98_b.json')['gpu'][i]['uuid']
  assert not (R/'locks'/gpu['uuid']).exists()
  return gpu['uuid']
 u=ready()
 global handle
 f=B.parent/'v77_official_me2_cem'/(u+'.lck')
 if f.exists():
  handle=f.open('r');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
 lock=X/'locks'/u;lock.mkdir()
 atexit.register(lambda:lock.rename(lock.with_name(u+'.released.'+str(time.time_ns()))))
 time.sleep(3);assert ready()==u
 save(lock/'owner',dict(pid=os.getpid(),time=time.time(),node=node,gpu=cards()[i],budget=budget(),protocol=sha(X/'f5/SHA256SUMS')))
 os.environ['CUDA_VISIBLE_DEVICES']=u
def run(i):
 assert i in [0,1,2] and read(X/'audit/ph_gate.json')['passed']
 for l in Path('f5/SHA256SUMS').read_text().splitlines():
  h,n=l.split('  ');assert sha('f5/'+n)==h
 sig=read('f5/protocol.yaml');assert sha(__file__)==sig['code'] and sha('source/fwd.py')==sig['engine']

 rf,t=setup()
 os.chdir(X)
 sc=dict(np=np,ndi=ndi)
 for f,a,b in [('predict.py','def starts','@torch.inference_mode()'),('border_gate.py','def mask2','def evaluate')]:
  s=(I/f).read_text();exec(s[s.index(a):s.index(b)],sc)
 P=rf.patch;assert P==(80,160,192)
 w=np.ones(P,'f')
 for ax,n in enumerate(P):
  shape=[1]*3;shape[ax]=n
  w*=np.exp(-.5*((np.arange(n)-(n-1)/2)/(n/8))**2).reshape(shape)
 w=w[40].copy()
 assert np.arange(300)[53-40:53+40][40]==53
 for arm in ['PH']:
  m=arm+'-'+str(15+i); dest=X/'f5'/m;dest.mkdir(exist_ok=True)
  os.chdir(PF);net=model(m,dest,rf,t);os.chdir(X)
  assert not any(p.requires_grad for p in net.parameters()) and not any(b.training for b in net.modules())
  sig0=read(X/'audit/ph_gate.json')['weights'][m];ver=[a._version for a in net.state_dict().values()]
  first=True
  with t.inference_mode():
   for k in keys:
    a,q=volume(k);raw=rawvol(k)
    assert min(a.shape[1:])>=160 and a.shape[2]>=192
    c=list(itertools.product(*[sc['starts'](n,p) for n,p in zip(a.shape[1:],P[1:])]))
    for row in [r for r in tab('f5/planes.csv') if r['case']==k]:
     z=int(row['z']);u=int(row['native']);pad=q['bbox_used_for_cropping']
     assert time.time()<datetime.datetime(2027,1,2,12,50,tzinfo=datetime.timezone.utc).timestamp(),'timebox'
     subj=k+'_'+str(z)
     f=dest/(subj+'.json')
     if f.exists():
      meta=read(f);assert meta['checkpoint']==sig0 and all(sha(dest/(subj+'_'+g+'.npy'))==meta[g] for g in ('REAL','REPEAT'));continue
     start=time.time();t.cuda.reset_peak_memory_stats()
     v=np.array(a[z-40:z+40]);assert len(v)==80 and dig(v[40])==row['center_sha']
     rep=np.broadcast_to(v[40],v.shape)
     assert all(np.array_equal(frame,v[40]) for frame in rep)
     meta=dict(row,model=m,checkpoint=sig0,protocol=sha(X/'f5/SHA256SUMS'),CNN_REAL=dig(v[40]),CNN_REPEAT=dig(rep[40]),VFM_REAL=dig(np.tile(v[40],(3,1,1))),VFM_REPEAT=dig(np.tile(rep[40],(3,1,1))),max_diff=max(float(np.max(np.abs(frame-v[40]))) for frame in v))
     for group,x in [('REAL',v),('REPEAT',rep)]:
      sums=np.zeros((3,*a.shape[1:]),'f');count=np.zeros_like(sums[0])
      for h in range(0,len(c),2):
       ss=[tuple(slice(j,j+p) for j,p in zip(r,P[1:])) for r in c[h:h+2]]
       inp=t.from_numpy(np.stack([x[(slice(None),)+sl] for sl in ss])).cuda()[:,None]
       with t.autocast('cuda',dtype=t.bfloat16):
        out=net(inp)[:,:,40].float()
        if first:
         other=net(inp)[:,:,40].float();assert t.equal(out,other)
         save(dest/'selfcheck.json',dict(same=True,hash=dig(out.cpu().numpy()),win=subj,tiles=len(ss),model=m,device=t.cuda.get_device_name(),env=t.__version__))
         first=False
       for sl,val in zip(ss,out.cpu().numpy()):
        sums[(slice(None),)+sl]+=val*w;count[sl]+=w
      assert count.min()>0
      crop=np.array(q['shape_after_cropping_and_before_resampling'][1:]);ratio=np.array(a.shape[1:])/crop
      lo=np.stack([ndi.affine_transform(l,np.diag(ratio),(ratio-1)/2,output_shape=tuple(crop),order=1,mode='nearest') for l in sums/count])
      ar=np.zeros((3,*raw.shape[1:]),'f'); ar[(slice(None),)+tuple(slice(l,r) for l,r in pad[1:])]=t.from_numpy(lo).sigmoid().numpy()
      ar[0][sc['mask2'](raw[u])]=0
      assert np.isfinite(ar).all()
      p=dest/(subj+'_'+group+'.npy')
      with p.with_suffix('.part').open('wb') as fp:np.save(fp,ar)
      p.with_suffix('.part').replace(p)
      meta[group]=sha(p)
     assert ver==[a._version for a in net.state_dict().values()]
     save(f,dict(meta,seconds=time.time()-start,peak=t.cuda.max_memory_reserved()/2**30,tiles=len(c)))
     print(m,subj,round(time.time()-start,1),meta['max_diff'],flush=True)
    del a,raw
  del net
if __name__=='__main__':
 claim(1)
 for n in range(3):run(n)
 print('PH_INFER_COMPLETE',flush=True)

