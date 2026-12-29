from geo import *
from scipy.spatial import cKDTree
def sampling(t,pos,arr,pre):
 pos=np.unique(pos)
 t[pre+'N']=len(pos)
 if not len(pos):return
 b,c,d=[a.ravel()[pos] for a in arr]
 for name,u in zip('BCD',[b,c,d]):
  t[pre+name]=float(u.mean(dtype='float64'))
  for q,v in zip([10,25,50,75,90],np.percentile(u,[10,25,50,75,90])):t[pre+name+str(q)]=float(v)
 t[pre+'pass']=float(np.mean((b>.85)&(c<.5)&(d>.25)))
 t[pre+'Clow']=float(np.mean(c<.3));t[pre+'Dhigh']=float(np.mean(d>.25))
def dirs(xy,z):return 'both' if xy and z else 'XY' if xy else 'Z' if z else 'noncontact'
def work(task):
 m,c=task;k=m+'_'+c
 if (D/(k+'.iface')).exists():return
 a=probs(m,c)
 ar=np.load(k+'.ids.npz');pr=ar['pred'];z1=ar['z1']
 g,ok=gt(c);del ok
 geo=np.load(c+'.geo.npz');sp=spacing(c)
 s,o,t,p,S,n=load(m,c,'V0')
 mks,num=nd.label((a[0]>.85)&(a[1]<.5)&(a[2]>.25),np.ones((3,3,3)))
 assert num==s['seedCC']
 boxes=nd.find_objects(g);relation=defaultdict(set)
 for i in n:
  bb=boxes[i-1];h=mks[bb];mask=(g[bb]==i)&(h>0)
  ids=np.unique((pr[bb][mask].astype('int64')<<32)+h[mask])
  for val in ids:
   if int(val&4294967295) in S[i]:relation[i,int(val>>32)].add(int(val&4294967295))
  assert set().union(*(relation[i,j] for j in o[i]))==S[i]
 del mks,h
 af=[]
 for j,q in p.items():
  for i,l in groups(q):
   name=f'p{i}_{l}'
   d=geo[name] if name in geo else np.empty((0,3),dtype=int)
   r=(pr.ravel()[d[:,0]]==j)&(pr.ravel()[d[:,1]]==j)
   xy=int(sum(d[:,2]!=0));z=len(d)-xy
   yes=int(bool(relation[i,j]&relation[l,j]))
   t0=dict(j=j,i=i,l=l,shared=yes,direction=dirs(xy,z),xy=xy,z=z,insideXY=int(((d[:,2]!=0)&r).sum()),insideZ=int(((d[:,2]==0)&r).sum()),major=int(2*q[i]>=n[i] and 2*q[l]>=n[l]),fraction=min(q[i]/n[i],q[l]/n[l]),retained=int(z1[j]>0))
   if yes and r.any():
    sampling(t0,d[r,:2].ravel(),a,'edge')
    sampling(t0,np.concatenate([geo['c'+str(e)] for e in (i,l)]),a,'core')
   af.append(t0)
 sf=[]
 for v in ('V0','V15'):
  s,o,t,p,S,n=load(m,c,v)
  for i,q in o.items():
   if i in t or len(q)<2:continue
   j,l=sorted(q,key=lambda h:(-q[h],h))[:2]
   bb=boxes[i-1];pp=pr[bb];gm=g[bb]==i
   mask=gm&(pp==j);other=gm&(pp==l)
   pairs=[];area=[0.,0.,0.];off=np.array([b.start for b in bb])
   for ax in range(3):
    left=[slice(None)]*3;left[ax]=slice(None,-1);left=tuple(left)
    right=[slice(None)]*3;right[ax]=slice(1,None);right=tuple(right)
    loc=np.argwhere((mask[left]&other[right])|(other[left]&mask[right]))
    if len(loc):
     area[ax]=len(loc)*float(np.prod(sp)/sp[ax]);pairs.extend([loc,loc+np.eye(3,dtype=int)[ax]])
   if pairs:
    axis='Z' if area[0]>sum(area[1:]) else 'XY' if area[0]<sum(area[1:]) else 'tie'
    route='faces';ix=np.vstack(pairs)
   else:
    q1,q2=[np.argwhere(y&~nd.binary_erosion(y)) for y in (mask,other)]
    gap,ix2=cKDTree(q2*sp).query(q1*sp)
    t1=gap<=gap.min()+1e-6
    ix=np.vstack((q1[t1],q2[ix2[t1]]))
    dz,dy,dx=(abs(q1[t1]-q2[ix2[t1]])*sp).mean(0)
    axis='Z' if dz>np.hypot(dx,dy) else 'XY';route='gap'
   r=dict(view=v,i=i,axis=axis,route=route,pure=int(all(len(p[h])==1 for h in q)))
   sampling(r,np.ravel_multi_index((ix+off).T,g.shape),a,'break')
   sf.append(r)
 (D/(k+'.iface')).write_text(json.dumps([af,sf]))
 print(k,len(af),len(sf),flush=True)
def safe2(t):
 try:work(t)
 except Exception:print(t,traceback.format_exc(),flush=True)
if __name__=='__main__':
 pending=set(itertools.product(M,V))
 with ProcessPoolExecutor(6) as pool:
  while pending:
   for m,c in list(pending):
    if (D/(m+'_'+c+'.ok')).exists() and (D/(c+'.geo.npz')).exists():
     pool.submit(safe2,(m,c));pending.remove((m,c))
   if pending:time.sleep(12)

