import torch,numpy as np
from scipy import ndimage as ndi
import torch.nn.functional as F
def critical(q,a,b):
 # 26-neighbor maximin via monotone level sets, deterministic plateau representative on a path
 st=np.ones((3,3,3));vals=np.unique(q)
 def conn(l):
  z=ndi.label(q>=l,st)[0]
  return z[a]!=0 and z[a]==z[b]
 lo=0;hi=len(vals)
 while lo+1<hi:
  m=(lo+hi)//2
  if conn(vals[m]):lo=m
  else:hi=m
 level=vals[lo]
 hits=np.argwhere(q==level)
 if len(hits)==1:return tuple(hits[0])
 from collections import deque
 todo=deque([a]);prev={a:None}
 while todo:
  x=todo.popleft()
  if x==b:break
  for z in np.ndindex(3,3,3):
   j=tuple(i+k-1 for i,k in zip(x,z))
   if all(0<=i<n for i,n in zip(j,q.shape)) and j not in prev and q[j]>=level:
    prev[j]=x;todo.append(j)
 x=b
 while q[x]!=level:x=prev[x]
 return x
def hinge(q,a,b,sign):
 key=critical(q.detach().cpu().numpy(),a,b)
 return F.relu(.05-sign*q[key])
def test():
 for sign in (1,-1):
  for xx in ([.1,0.,.2],[.1,0.,0.]):
   q=torch.tensor(xx,requires_grad=True)
   loss=hinge(q.view(1,1,3),(0,0,0),(0,0,2),sign)
   loss.backward()
   assert q.grad.sum()==-sign and (q.grad!=0).sum()==1 and q.grad[0]==0
 assert critical(np.array([[[.1,-.4],[-.3,.2]]]),(0,0,0),(0,1,1))==(0,0,0)
 print('signed path gradient and ties PASS',flush=True)
def penalty(p,y,ok):
 # MALIS-inspired, not full MALIS. Packed labels have no ID. Only valid adjacent B,C,D=0 pairs and connected interior paths.
 terms={1:[],-1:[]}
 for i in range(len(y)):
  fg,c,d=y[i].detach().cpu().numpy()
  valid=ok[i].detach().cpu().numpy()>0
  face=(fg>.5)&(c>.5)&(d==0)&valid
  if not face.any():continue
  u=np.argwhere(face)
  for mid in u[np.linspace(0,len(u)-1,min(16,len(u)),dtype=int)]:
   sl=tuple(slice(int(j)-4,int(j)+5) for j in mid)
   if (mid<4).any() or (mid+4>=fg.shape).any() or not valid[sl].all():continue
   interior=(d[sl]>.25)&(c[sl]<.3)
   lab,n=ndi.label(interior)
   if n<2:continue
   # require straight high-D cores separated by exactly a continuous zero-contact band
   for axis in range(3):
    line=[4]*3;line[axis]=slice(None);line=tuple(line)
    ids=lab[line];a0=np.flatnonzero(ids[:4]);b0=np.flatnonzero(ids[5:])+5
    if not len(a0) or not len(b0):continue
    l,r=a0[-1],b0[0]
    cross=face[sl][line][l+1:r]
    if ids[l]==ids[r] or not (fg[sl][line][l:r+1]>.5).all() or cross.sum()!=2 or not (cross[1:]&cross[:-1]).any():continue
    def pt(j):
     x=[4]*3;x[axis]=int(j);return tuple(x)
    b0,c0,d0=p[(i,slice(None))+sl]
    q=torch.minimum(torch.minimum(b0-.5,.3-c0),d0-.25)
    a,b=pt(l),pt(r)
    z=np.argwhere(lab==ids[l])
    z=z[np.argmax(((z-np.array(a))**2).sum(1))]
    if np.linalg.norm(z-np.array(a))<2:continue
    terms[1].append(hinge(q,a,tuple(z),1))
    terms[-1].append(hinge(q,a,b,-1))
    break
   if len(terms[1])>=3:break
 if not terms[1]:return p[0,0,0,0,0]*0
 return .5*sum(torch.stack(x).mean() for x in terms.values())
if __name__=='__main__':test()

