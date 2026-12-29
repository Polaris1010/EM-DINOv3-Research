from plan import *
import pandas as pd
G=U/'abba'
rows=[]
for k in V:
 with np.load(G/(k+'.npz')) as q:w=q['windows'];pts=q['queries']
 for m in ['P','15']:
  for j,(z,y,x) in enumerate(w):
   a=np.load(G/f'{m}_{k}_{j}.npy').astype('f4')
   assert np.isfinite(a).all()
   sub=pts[pts[:,0]==j];_,t,Y,X,dy,dx,*_=sub.T
   for phase,(sx,sy) in enumerate([(8,0),(0,8),(8,8)],1):
    def indices(sx,sy):return ((Y-sy)//16)*12+(X-sx)//16
    u=indices(0,0);v=indices(sx,sy)
    ix=np.unique(u*144+v)
    A=a[0][:,ix//144];B=a[phase][:,ix%144]
    mid=(A+B)*.5;H=(A-B)*.5
    signal=np.mean(np.square(H.mean(axis=0)))
    for pat,s in [('ABAB',[1,-1,1,-1]),('ABBA',[1,-1,-1,1])]:
     for off in range(4):
      sg=np.asarray(s)[(z+np.arange(4)+off)%4,None,None]
      y0=np.mean(sg*mid,axis=0)
      assert np.max(abs(y0-(((mid+sg*H)*sg).mean(0)-H.mean(0))))<1e-4
      err=np.mean(y0**2)
      rows.append(dict(case=k,model=m,window=j,z=z,phase=phase,method=pat,off=off,cells=len(ix),signal=signal,error=err,ratio=err/signal if signal else None,first=np.mean(np.diff(mid,axis=0)**2),second=np.mean(np.diff(mid,n=2,axis=0)**2)))
pd.DataFrame(rows).to_csv(G/'vector_energy.csv',index=False)
print(len(rows))
