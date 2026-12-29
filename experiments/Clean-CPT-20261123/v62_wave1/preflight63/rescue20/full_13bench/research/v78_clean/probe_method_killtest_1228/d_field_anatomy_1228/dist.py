from work import *
def row(m,c,k,y,x,joint):
 e=y.astype('d')-x
 q=np.quantile(y,[.1,.25,.5,.75,.9,.99]) if len(y) else [None]*6
 a=dict(model=m,case=c,region=k,N=len(y),MAE=abs(e).mean(),Bias=e.mean(),meanD=y.mean(dtype='d'),meanGT=np.mean(x,dtype='d'),passD=(y>.25).mean(),passBCD=joint.mean() if joint is not None else None,low=(y<=.1).mean(),high=(y>.5).mean())
 a.update(dict(zip('p10 p25 p50 p75 p90 p99'.split(),q)))
 return a
def run(c):
 try:
  g,ok=gt(c)
  if ok is None:ok=np.ones_like(g,bool)
  a=np.empty_like(g,dtype='i2');build(g,ok,a);dg=(a&4095).astype('f')/4095;del a
  _,touch=outline(g,ok)
  assert not dg[touch].any()
  idx=np.flatnonzero(g);lab=g.ravel()[idx];n=np.bincount(lab)
  ids=np.flatnonzero(n);peak=np.zeros(len(n));np.maximum.at(peak,lab,dg.ravel()[idx])
  K=load('H-16',c,'V0')[0]['K']
  print(c,len(ids),K,time.ctime())
  for m in ['H-16','HM-16','PH-16']:
   key=c+'_'+m
   if (W/(key+'.dist.csv')).exists():continue
   root=B/'cache'/(m+'_'+c)
   if not all((root/(str(j)+'.npy')).is_file() for j in range(3)):
    print('missing',key);continue
   b,x,d=[np.load(root/f'{j}.npy') for j in range(3)]
   assert all(t.shape==g.shape and 0<=t.min()<=t.max()<=1 for t in [b,x,d])
   bc=(b>.85)&(x<.5);bg=(g==0)&ok&(b>.5);del b,x
   rows=[];hist=[]
   for k,mask in [('BG',bg),('Touch',touch),('Core',dg>.5)]:
    ix=np.flatnonzero(mask);y=d.ravel()[ix];xx=dg.ravel()[ix];z=bc.ravel()[ix]&(y>.25)
    rows.append(row(m,c,k,y,xx,z))
    hist.append(np.histogram(y,bins=20,range=(0,1))[0])
   peaks=np.zeros(len(n));np.maximum.at(peaks,lab,d.ravel()[idx])
   for k,L in [('Small',ids[n[ids]<K]),('Large',ids[n[ids]>=K])]:
    if len(L):rows.append(row(m,c,k,peaks[L],peak[L],None))
   np.savez(key+'.details',ids=ids,vox=n[ids],gt=peak[ids],pred=peaks[ids],K=K,hist=hist)
   save(key+'.dist.csv',rows)
   del d,bc,bg
   print(key,time.ctime())
 except:traceback.print_exc()
if __name__=='__main__':
 with ProcessPoolExecutor(11) as pool:list(pool.map(run,V))

