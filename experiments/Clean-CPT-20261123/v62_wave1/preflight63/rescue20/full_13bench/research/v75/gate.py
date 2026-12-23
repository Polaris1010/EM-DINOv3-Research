from real_fusion import *
import copy
class Select(RealGeometry):
 def __init__(self,cnn,vit,mode):
  super().__init__(cnn,vit)
  self.mode=mode
  if mode=='S7': self.q=nn.Parameter(torch.zeros(1,3,1,1,1))
  else:self.q=nn.Conv3d(7,3,1);nn.init.zeros_(self.q.weight);nn.init.zeros_(self.q.bias)
  self.ema=None
 def train(self,mode=True):
  super().train(mode)
  return self
 def forward(self,x):
  z=self.cnn.encoder(x)
  off=self.cnn.decoder(z)
  on=super().forward(x)
  single=torch.is_tensor(on)
  if single:off,on=[off],[on]
  with torch.autocast('cuda',enabled=False):
   self.pair=(off[0].detach().float(),on[0].detach().float())
   vals=[];self.gs=[]
   for a,b in zip(off,on):
    a,b=a.float(),b.float()
    if self.mode=='S7': q=self.q
    else:q=self.q(torch.cat([a,b,1-F.cosine_similarity(a,b,dim=1,eps=1e-5).unsqueeze(1)],1))
    self.gs.append(q)
    vals.append(a+q.sigmoid()*(b-a))
   return vals[0] if single else vals
 def ema_target(self,x):
  if self.ema is None:
   self.ema={k:t.detach().clone() for k,t in self.named_parameters() if t.requires_grad}
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
   for k,t in self.named_parameters():
    if k in self.ema:self.ema[k].lerp_(t.detach(),.01)
   torch.func.functional_call(self,self.ema,x)
   self.teacher=self.pair
 def benefit(self,y,valid):
  def loss(x):
   return torch.cat([F.binary_cross_entropy_with_logits(x[:,:2],y[:,:2],reduction='none'),F.smooth_l1_loss(x[:,2:],y[:,2:],reduction='none')],1)
  with torch.autocast('cuda',enabled=False):
   u=loss(self.teacher[0])-loss(self.teacher[1])
   w=valid[:,None].expand_as(u).clone()
   w[:,1:]*=1+5*((y[:,1:2]>.5)&(y[:,2:]<.25))
   return (w*F.binary_cross_entropy_with_logits(self.gs[0],(10*u).sigmoid(),reduction='none')).sum()/w.sum().clamp_min(1)

