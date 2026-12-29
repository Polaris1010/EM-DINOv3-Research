from base import *
from scipy import ndimage as nd
R=U/'pairs'
R.mkdir(exist_ok=True)
def calculate(k):
 g,v,_=loadgt(k)
 hh,ww=g.shape[1:]
 pr=[probs(j,k) for j in range(2)]
 faces=defaultdict(lambda:[0,0,[]])
 xy=set()
 for z,a in enumerate(g):
  b,c,d=(t[z] for t in pr[1])
  lab=nd.label((b>.85)&(c<.50)&(d>.25),np.ones((3,3)))[0]
  xy.update(shared(graph(g[z:z+1],v[z:z+1],lab[None])))
  for ax,(s,t,off) in enumerate([(np.s_[:,:-1],np.s_[:,1:],1),(np.s_[:-1,:],np.s_[1:,:],ww),(np.s_[:,:],np.s_[:,:],ww*hh)]):
   zz=z+int(ax==2)
   if zz==len(g):continue
   x,y=a[s],g[zz][t]
   m=(x!=y)&(x>0)&(y>0)&v[z][s]&v[zz][t]
   i,j=np.nonzero(m)
   if not len(i):continue
   u,w=x[i,j].astype('int64'),y[i,j].astype('int64')
   code=(np.minimum(u,w)<<32)+np.maximum(u,w)
   order=code.argsort()
   val,ii,cnt=np.unique(code[order],return_index=True,return_counts=True)
   pos=(z*ww*hh+i*ww+j)[order]
   for n,l,size in zip(val,ii,cnt):
    rec=faces[(str(n>>32),str(n&4294967295))]
    rec[int(ax==2)]+=int(size)
    rec[2].append(np.concatenate([pos[l:l+size],pos[l:l+size]+off]))
 print('faces',k,len(faces),time.ctime())
 import threading
 while not all(tag(j,k).exists() for j in (0,1)):threading.Event().wait(20)
 p,q=[json.load(tag(j,k).open()) for j in (0,1)]
 rows=[];ids=defaultdict(list)
 for (a,b),(x,y,idx) in faces.items():
  def sep(r):return a in r['hit'] and b in r['hit'] and r['hit'][a]!=r['hit'][b]
  if not sep(p):continue
  def common(w):return set(q[w].get(a,[]))&set(q[w].get(b,[]))
  if sep(q):group='both'
  elif common('mapping'):group='new'
  else:continue
  missing=sum(not q['post'].get(i) for i in (a,b))
  stage='shared_seed' if common('post') else ['ws_bridge','one_missing','both_missing'][missing]
  pts=np.unique(np.concatenate(idx))
  ids[group].append(pts)
  rows.append(dict(case=k,gt1=a,gt2=b,group=group,stage=stage,xy=x,z=y,z_frac=y/(x+y),raw_shared=int(bool(common('pre'))),xy_break=int(tuple(map(int,(a,b))) not in xy),contact_voxels=len(pts)))
 data={}
 for group,li in ids.items():
  pts=np.sort(np.concatenate(li))
  for j in range(2):
   data[group+str(j)]=np.stack([t.reshape(-1)[pts] for t in pr[j]])
 np.savez(R/(k+'.npz'),**data)
 put(R/(k+'.json'),dict(pairs=rows,adj=len(faces)))
 print('saved',k,time.ctime())
if __name__=='__main__':
 import threading
 side=int(sys.argv[1])
 todo=[ts.pyra] if side==2 else (V+keys)[side::2]
 while todo:
  for k in todo.copy():
   if (R/(k+'.json')).exists():todo.remove(k);continue
   if side<2 and not all(tag(j,k).exists() for j in (0,1)):continue
   calculate(k);todo.remove(k)
  if todo:threading.Event().wait(20)
