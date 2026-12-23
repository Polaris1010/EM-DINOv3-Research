from probe import *
import itertools,time
def match(feat,img,sp):
 # sample both lattices independently of labels
 n=img.shape[-1]
 grid=torch.arange(2,n,4,device='cuda')
 y,x=torch.meshgrid(grid,grid,indexing='ij')
 xy=torch.stack([x,y],-1).reshape(-1,2)
 h=n//16
 v=F.normalize(F.grid_sample(feat.transpose(1,2).reshape(2,-1,h,h).float(),((xy.float()+.5)*2/n-1)[None,None].expand(2,-1,-1,-1),align_corners=False,padding_mode='border')[:,:,0],dim=1)
 dz,dy,dx=sp
 rad=min(192.,max(64.,dz*3))
 dd=xy.float()*xy.new_tensor([dx,dy],dtype=torch.float)
 dist=torch.cdist(dd,dd)
 sim=v[0].T@v[1]
 score=sim.masked_fill(dist>rad,-torch.inf)
 val,j=score.topk(5,1)
 rev=score.argmax(0)
 best=j[:,0]
 back=rev[best]
 ar=torch.arange(len(best),device='cuda')
 margin=val[:,0]-val[:,1]
 ncoll=torch.bincount(best,minlength=len(best))[best].float()
 def arr(a):return a.detach().cpu().numpy()
 yy,xx=arr(y).ravel(),arr(x).ravel()
 gray=abs(img[0,yy,xx]-img[1,yy,xx])/255
 f=np.stack([arr(1-sim.diag()),gray,arr(1-val[:,0]),arr(-margin),arr(dist[ar,back]/rad),arr(ncoll),arr(dist[ar,best]/rad),arr(val[:,0]-sim.diag()),arr((back!=ar).float())],1)
 assert np.isfinite(f).all()
 return yy,xx,arr(j),f,rad

