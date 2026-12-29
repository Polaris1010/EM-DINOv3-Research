from plan import *
import gpu
from scipy import ndimage as ndi
src=(B/'predict.py').read_text()
exec(src[src.index('def starts'):src.index('@torch.inference_mode()')])
src2=(B/'border_gate.py').read_text()
exec(src2[src2.index('def mask2'):src2.index('def evaluate')])
def shift(j,z):
 b=j=='Bxy' or (j=='ABAB' and z%2) or (j=='ABBA' and z%4 in [1,2])
 return 8*int(b or j=='Bx'),8*int(b or j=='By')
def alternate(net,x,wins,ref,j):
 import torch
 t=[];sh=[]
 for z,y,a in wins:
  s=[shift(j,int(z)+l) for l in range(80)]
  t.extend([ref[z+l,y+dy:y+dy+160,a+dx:a+dx+192] for l,(dx,dy) in enumerate(s)])
  sh.append(s)
 parts=[net.vit.get_intermediate_layers(v.repeat(1,3,1,1),n=[5,11,17,23]) for v in torch.from_numpy(np.stack(t)).cuda()[:,None].split(16)]
 f=net.fusion
 skips=list(net.cnn.encoder(x))
 with torch.autocast('cuda',enabled=False):
  h=torch.cat([p(torch.cat(v).float()) for p,v in zip(f.reduce,zip(*parts))],-1).reshape(len(x),80,10,12,64)
  for i,c in enumerate(gpu.rf.centers(net.cnn.encoder,skips)):
   iz=c[:,0,0,0].long();assert (iz==c[:,0,0,0]).all()
   s=torch.tensor(sh,device=x.device)[:,iz]
   # integer pixel centres have nearest token floor((pixel-shift)/16)
   g=(c[None,...,[2,1]]-s[:,:,None,None,:]).div(16,rounding_mode='floor').long()
   xx,yy=g.unbind(-1)
   a=h[torch.arange(len(x),device=x.device)[:,None,None,None],iz[None,:,None,None],yy.clamp(0,9),xx.clamp(0,11)].permute(0,4,1,2,3)
   b=skips[i+2]
   skips[i+2]=(b.float()+f.gates[i]*f.out[i](a)).to(b.dtype)
 return net.cnn.decoder(skips)
def run(net,m,k,j):
 import torch
 start=time.time();torch.cuda.reset_peak_memory_stats()
 dst=root(m,k,j);dst.mkdir()
 im=img(k);info=props(k);patch=(80,160,192)
 orig=im.shape
 pads=[(max(0,p-n)//2,max(0,p-n)-max(0,p-n)//2) for n,p in zip(orig,patch)]
 alt=j in phases
 if alt:
  assert min(orig)>=80 and orig[1]>=160 and orig[2]>=192
  pads=[(0,0)]+[(0,(-int(n))%16) for n in orig[1:]]
  im=np.pad(im,pads,mode='reflect')
  ref=np.pad(im,[(0,0),(0,8),(0,8)],mode='reflect')
 elif any(sum(v) for v in pads):im=np.pad(im,pads)

 weight=np.ones(patch,np.float32)
 for axis,n in enumerate(patch):
  a=np.exp(-.5*((np.arange(n)-(n-1)/2)/(n/8))**2)
  shape=[1]*3;shape[axis]=n;weight*=a.reshape(shape)
 grid=[starts(n,p) if not alt or i==0 else starts(n//16,p//16)*16 for i,(n,p) in enumerate(zip(im.shape,patch))]
 coords=list(itertools.product(*grid))
 sums=np.zeros((3,*im.shape),np.float32);count=np.zeros(im.shape,np.float32)
 def hook(mod,inp,out):
  a=mult(m,j)
  return [inp[1][0]+a*(out[0]-inp[1][0]),out[1]]
 hd=None if alt else net.fusion.register_forward_hook(hook)
 try:
  for i in range(0,len(coords),2):
   wins=coords[i:i+2]
   slices=[tuple(slice(a,a+p) for a,p in zip(v,patch)) for v in wins]
   x=torch.from_numpy(np.stack([im[sl] for sl in slices])).cuda()[:,None]
   with torch.autocast('cuda',dtype=torch.bfloat16): y=alternate(net,x,wins,ref,j) if alt else net(x)
   assert torch.isfinite(y).all()
   for sl,v in zip(slices,y.float().cpu().numpy()):
    sums[(slice(None),)+sl]+=v*weight
    count[sl]+=weight
   if i%200==0:print(time.ctime(),k,j,i,len(coords),time.time()-start)
 finally:
  if hd:hd.remove()
 assert count.min()>0
 sums/=count;del count
 sums=sums[(slice(None),)+tuple(slice(a,a+n) for (a,b),n in zip(pads,orig))]
 crop=np.array(info['shape_after_cropping_and_before_resampling'])
 offsets=[l for l,r in info['bbox_used_for_cropping']]
 ratio=np.array(orig)/crop
 arr=[np.lib.format.open_memmap(dst/f'{i}.npy',mode='w+',dtype='f4',shape=tuple(info['shape_before_cropping'])) for i in range(3)]
 for z in range(0,crop[0],8):
  size=(min(8,crop[0]-z),*crop[1:])
  offset=(ratio-1)*.5+[ratio[0]*z,0,0]
  logits=np.stack([ndi.affine_transform(x,np.diag(ratio),offset,output_shape=size,order=1,mode='nearest') for x in sums])
  sl=tuple(slice(a,a+n) for a,n in zip(np.array(offsets)+[z,0,0],size))
  for a,v in zip(arr,torch.from_numpy(logits).sigmoid().numpy()):a[sl]=v
 raw=np.asanyarray(rs.nib.load(rs.paths(k)[0]).dataobj)
 for z,b in enumerate(arr[0]):b[mask2(np.asanyarray(raw[:,:,z]).T)]=0
 for a in arr:a.flush()

 dump(dst/'ready',dict(key=fingerprint(m,k,j),model=m,case=k,variant=j,amp=mult(m,j),gpu=gpu.uid,sec=time.time()-start,peak=torch.cuda.max_memory_reserved()/2**30,grid=grid,sha=[stamp(a) for a in arr]))
def main(i,E):
 import torch,shutil,traceback
 from torch import inference_mode
 m=['P','15','16','P'][i] if E else list(M)[i]
 todo=[(j,k) for j in (phases if E else jobs(m)[1:]) for k in valorder()]
 if E:
  assert (U/'status/E3release').exists()
  if i==3:todo=[t for t in todo if t[1] in valorder()[:2]]
  if i==0:todo=[t for t in todo if t[1] not in valorder()[:2]]
 net=gpu.model(m)
 with inference_mode():
  for j,k in todo:
   dest=root(m,k,j)
   if (dest/'ready').exists():
    assert read(dest/'ready')['key']==fingerprint(m,k,j)
    continue
   while mem()<90 or shutil.disk_usage(U).free<2**41 or sum((root(m,l,v)/'ready').exists() and not result(m,l,v).exists() for v,l in todo)>=14:timewait(60)
   try:guard(key(m,k,j))
   except FileExistsError:continue
   try:run(net,m,k,j);print('DONE',j,k)
   except Exception:
    dump(U/'status'/(key(m,k,j)+'.fail'),dict(reason=traceback.format_exc()))
    raise
if __name__=='__main__':
 i=int(sys.argv[1]);gpu.claim(i);gpu.init()
 main(i,len(sys.argv)>2)
