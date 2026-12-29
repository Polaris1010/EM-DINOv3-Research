from interfaces_cpu import *
def one(c):
 f=W/(c+'.hist.npz')
 if f.exists():return
 g,ok=gt(c);C=probs('H-16',c)[1]
 # thin local constriction: same-ID run <= 3, bilateral endpoints observable
 thin=np.zeros_like(g,bool)
 for ax in range(3):
  a=np.moveaxis(g,ax,0);t=np.moveaxis(thin,ax,0)
  for l,r in [(1,1),(2,1),(1,2),(2,2)]:
   b=a[l:-r];v=(b>0)&(a[:-l-r]!=b)&(a[l+r:]!=b)
   if ok is not None:
    u=np.moveaxis(ok,ax,0);v&=u[:-l-r]&u[l+r:]
   t[l:-r]|=v
 h=np.zeros((4,65536),'i8');s=np.zeros(4)
 for z in range(0,len(g),8):
  for ax in range(3):
   l=[slice(z,z+8),slice(None),slice(None)];r=l.copy()
   l[ax]=slice(z,min(z+8,len(g)-1)) if ax==0 else slice(None,-1)
   r[ax]=slice(z+1,z+9) if ax==0 else slice(1,None)
   l=tuple(l);r=tuple(r);a=g[l];b=g[r];valid=(a>0)|(b>0)
   if ok is not None:valid&=ok[l]&ok[r]
   a=a[valid];b=b[valid]
   x=((C[l][valid]+C[r][valid])*.5).astype('d')
   k=np.where((a==0)|(b==0),0,np.where(a!=b,1,np.where(thin[l][valid]&thin[r][valid],3,2)))
   h+=np.bincount(65536*k+np.rint(x*65535).astype('i8'),minlength=4*65536).reshape(h.shape)
   s+=np.bincount(k,x,minlength=4)
 with f.open('xb') as fd:np.savez(fd,h=h,s=s)
 print(c,h.sum(1))
if __name__=='__main__':
 with ProcessPoolExecutor(6) as pool:list(pool.map(one,V))

