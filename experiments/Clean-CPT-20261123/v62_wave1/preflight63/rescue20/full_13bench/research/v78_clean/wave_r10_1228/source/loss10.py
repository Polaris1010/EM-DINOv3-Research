import os,torch
from torch.nn import functional as F
from switches import distance
assert 'EM_STAGE2_RMS_CAP' not in os.environ
def touch(ids,v,cem):
 out=torch.zeros_like(v)
 for axis in ([-2,-1] if cem else [-3,-2,-1]):
  a,b=ids.swapaxes(0,axis),v.swapaxes(0,axis)
  uv=(a[1:]!=a[:-1])&(a[1:]>0)&(a[:-1]>0)&b[1:]&b[:-1]
  dst=out.swapaxes(0,axis)
  dst[1:]|=uv;dst[:-1]|=uv
 return out
def avg(x,mask):
 return (mask*x).sum()/mask.sum().clamp_min(1)
def corepen(d,t,ids,v):
 key=ids.long()+torch.arange(len(ids),device=d.device).view(-1,1,1,1)*32768
 fg=v&(ids>0)
 core=fg&(t>=.50)
 # unique positive (sample,id), includes fragments sharing the same input ID
 selected=key[core]
 ii,inv,count=torch.unique(selected,return_inverse=True,return_counts=True)
 num=F.relu(.55-d[core]).square()/count[inv].float()
 return num.sum()/max(1,ii.numel()),ii.numel(),torch.unique(key[fg]).numel()-ii.numel()
def calc(p,y,ok,ids,cem,level,peak,zib,hn=True,known=None):
 b,d=p[:,0].float(),p[:,2].float()
 t=y[:,2].float()
 v=ok.bool();fg=y[:,0]>.5
 base=distance(p,y,ok,'L1')
 raw=base
 zero=d.sum()*0.
 nt=ne=ng=ncore=nmiss=0
 lt=lh=lp=zero
 wt=v
 if level==0:
  bad=(v&((ids>0)!=fg)).sum()
  if bad.item():raise ValueError(('ID-misaligned',bad.item()))
  all_t=touch(ids,v,cem)
  ct=all_t&(t==0)
  nt=ct.sum();ne=(all_t&~ct).sum()
  g=v&~fg&(ids==0)&((b.detach()>.30)|(d.detach()>.15))
  ng=g.sum()
  if hn:
   pen=F.relu(d-.10).square()
   lt,lh=avg(pen,ct),avg(pen,g)
  if peak and not cem:lp,ncore,nmiss=corepen(d,t,ids,v)
 if zib and cem:
  known=(ct|(v&~fg&(ids==0))) if level==0 else known
  wt=known&v&(t==0)
  masks=torch.stack([v&fg,v&~fg])
  n=masks.flatten(1).sum(1)
  err=F.smooth_l1_loss(d,t,reduction='none')
  base=(((err*wt*masks).flatten(1).sum(1)/n.clamp_min(1)).sum()/(n>0).sum().clamp_min(1))
 vals=[raw,base,lt,lh,lp,nt,ne,ng,ncore,nmiss,(v&fg).sum(),(v&~fg).sum(),(wt&fg).sum(),(wt&~fg).sum()]
 return base+lt+lh+.5*lp,torch.stack([torch.as_tensor(x,device=d.device,dtype=torch.float32).detach() for x in vals])

