from official import *
O=Path(os.environ['orig'])
W=O/'supplement_v2'
assert W.resolve()==Path.cwd().resolve() and W==Path(os.environ['w'])
def save(name,rows):
 with (W/name).open('x',newline='') as h:
  u=csv.DictWriter(h,fieldnames=list(rows[0]));u.writeheader();u.writerows(rows)
def raw(c):
 assert c in V
 return np.ascontiguousarray(np.asarray(nib.load(dev/Path(cases[c]['image']).name).dataobj).T)

def one(c):
 if (W/(c+'.bound.npz')).exists():return
 gt0,ok=gt(c);G=gt0.ravel();D0=raw(c);im=D0.ravel();sd=im.std(dtype='d')
 s,g,t,p,S,n=load('H-16',c,'V0')
 mm={tuple(sorted((int(i['i']),int(i['l'])))) for i in merged if i['case']==c}
 flag=np.zeros(G.size,'u1');rows=[];geo=np.load(D/(c+'.geo.npz'))
 for key in geo.files:
  if not key.startswith('p'):continue
  i,j=map(int,key[1:].split('_'));e=geo[key]
  h=1 if i in t and j in t else 2 if (i,j) in mm else 4
  ix=np.unique(e[:,:2]);flag[ix]|=h
  if h==4:continue
  for ax,step in enumerate((gt0.shape[1]*gt0.shape[2],gt0.shape[2],1)):
   a=e[e[:,2]==ax,0]
   if not len(a):continue
   # opposing face at indices 0,1, with one inward sample on each side
   def safe(a,l,r):
    q=(a//step)%gt0.shape[ax];return a[(q>=l)&(q+r<gt0.shape[ax])]
   a=safe(a,1,2)
   a=a[(G[a-step]==G[a])&(G[a+2*step]==G[a+step])]
   def metrics(k):
    b,u,v,d=[im[k+step*r].astype('d') for r in (-1,0,1,2)]
    return np.array([(b+d-u-v)/(2*sd),abs(u-v)/sd,(abs(b-u)+abs(v-d))/(2*sd)])
   pieces=[]
   for sign in [-1,1]:
    k=safe(a,5 if sign==-1 else 1,6 if sign==1 else 2)
    o=k+4*step*sign
    u=np.logical_and.reduce([G[k+(sign==1)*step]==G[o+r*step] for r in (-1,0,1,2)])
    if u.any():pieces.append(np.vstack((metrics(k[u]),metrics(o[u]))))
   if not pieces:continue
   v=np.hstack(pieces)
   rows.append(dict(case=c,pair=key,group=['','separated','merged'][h],axis=ax,N=v.shape[1],**dict(zip('dark gradient flank nullDark nullGradient nullFlank'.split(),v.mean(1)))))
 if rows:save(c+'.contrast.csv',rows)
 outer=gt0==0
 if ok is not None:outer &=ok
 outer=nd.binary_dilation(outer,nd.generate_binary_structure(3,1)).ravel()&(G>0)&(flag==0)
 bcd=probs('H-16',c)
 data={}
 for k,idx in [('outer',outer),('separated',flag==1),('merged',flag==2),('other',(flag>0)&(flag!=1)&(flag!=2))]:
  ix=np.flatnonzero(idx)
  data[k]=np.stack([x.ravel()[ix] for x in bcd])
 print(c,[len(x[0]) for x in data.values()],len(rows))
 np.savez(W/(c+'.bound.npz'),**data)
def safeone(c):
 try:one(c)
 except:traceback.print_exc()
if __name__=='__main__':
 merged=[r for r in read(D/'pairs.csv') if r['model']=='H-16' and r['shared']=='1' and r['major']=='1']
 with ProcessPoolExecutor(6) as pool:list(pool.map(safeone,V))

