from core import *
import gpu,threading
i=int(sys.argv[1]);gpu.claim(i);gpu.init()
import torch
from torch.nn.functional import normalize
m=['P','15','P','15'][i]
net=gpu.model(m)
G=U/'abba'
def encode(x):
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
  return net.vit.get_intermediate_layers(torch.from_numpy(x).cuda()[:,None].repeat(1,3,1,1),n=[23])[0].float().cpu().numpy().reshape(-1,4,144,1024)
for k in V:
 while not (G/(k+'.json')).exists():threading.Event().wait(5)
 with np.load(G/(k+'.npz')) as q:w=q['windows'];pts=q['queries']
 im=img(k)
 data=[]
 for j,(z,y,x) in enumerate(w):
  if j%2!=i//2:continue
  rng=np.random.default_rng(20261227+j)
  crop=im[z:z+4,y:y+200,x:x+200]
  a=encode(np.concatenate([crop[:,b:b+192,l:l+192] for l,b in [(0,0),(8,0),(0,8),(8,8)]]))
  assert np.array_equal(a[0],encode(np.tile(crop[:,:192,:192],(4,1,1)))[0])
  np.save(G/f'{m}_{k}_{j}.npy',a.astype('f2'))
  a/=np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-10)
  sub=pts[pts[:,0]==j];_,t,Y,X,dy,dx,label,id0,id1,h,slant,end,*_=sub.T
  for phase,(sx,sy) in enumerate([(8,0),(0,8),(8,8)],1):
   def vals(p,shift):
    u=(Y-shift*sy)//16*12+(X-shift*sx)//16
    v=(Y+dy-shift*sy)//16*12+(X+dx-shift*sx)//16
    perm=rng.permutation(144)
    def cos(u,v):return np.maximum(0,1-(a[p][:,u]*a[p][:,v]).sum(-1))*(u!=v)[None,:]
    return cos(u,v),cos(perm[u],perm[v]),u==v
   A,randomA,sa=vals(0,0);B,randomB,sb=vals(phase,1)
   idx=np.arange(len(t))
   sig=((A-B)/2).mean(0)**2
   mid=(A+B)/2
   def emit(method,cycle,dist,err):
    central=dist[t,idx]
    zmean=(2*central+dist[t-1,idx]+dist[t+1,idx])/4
    for l in idx:

     data.append((j,l,t[l],label[l],phase,method,cycle,central[l],zmean[l],err[l],sig[l],sa[l],sb[l],slant[l],end[l],id0[l],id1[l],np.abs(np.diff(mid[:,l])).mean(),np.abs(np.diff(mid[:,l],n=2)).mean()))
   for method,val in [('A',A),('repeat',A),('B',B),('dual',mid),('random',(randomA+randomB)/2)]:emit(method,-1,val,np.zeros_like(sig))
   for pattern,sign in [('ABBA',[1,-1,-1,1]),('ABAB',[1,-1,1,-1]),('balanced',rng.permutation([1,1,-1,-1]))]:
    for off in range(4):
     s=np.asarray(sign)[(z+off+np.arange(4))%4,None]
     emit(pattern,off,np.where(s>0,A,B),((s*mid).mean(0))**2)
 p=G/f'probe{i}_{k}.csv'
 with p.open('x') as file:
  cw=csv.writer(file);cw.writerow('window query t y phase method cycle center weighted error signal sameA sameB slant end id0 id1 diff1 diff2'.split());cw.writerows(data)
 print(k,len(data))
dump(G/f'end{i}.json',dict(model=m,gpu=gpu.uid,peak=torch.cuda.max_memory_reserved()/2**30))
