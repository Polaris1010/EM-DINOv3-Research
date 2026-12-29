from geo import *
cap=read(G/'R.json')['nm']
def test():
 a=np.zeros((9,13,19),int)
 a[1:8,1:12,1:8]=1;a[1:8,1:12,8:18]=2
 r=[]
 for i in [1,2]:
  z,y=fields(a==i,[30,8,8])
  assert (z<=y+1e-6).all() and (z[a==i].min()==8)
  r.append(float(z.max()))
 dump(G/'two_touch.json',dict(maxima=r))
def bycase(k):
 rows=[];rc=[];P=[cached(m,k) for m in ['P','15','16']]
 sp=spacing(k)
 for i,m,g,b in complete(k,False):
  if m is None:continue
  other=(g>0)&~m
  t=nd.binary_dilation(other)&m
  if not t.any():continue
  z,y=fields(m,sp);normz,normy=fields(m,[1,1,1])
  z=np.minimum(z/cap,1);y=np.minimum(y/cap,1)
  normz[t]=0;normz/=max(1,normz.max())
  normy[nd.binary_dilation(other,structure=np.pad(nd.generate_binary_structure(2,1)[None],((1,1),(0,0),(0,0))))]=0
  normy/=np.maximum(1,normy.max(axis=(1,2),keepdims=True))
  pts=np.array(np.nonzero(t))
  yx={}
  for ax in range(3):
   for sg in [-1,1]:
    nb=pts.copy();nb[ax]+=sg
    val=g[tuple(nb)]
    for j in np.unique(val[(val!=i)&(val>0)]):
     lab=yx.setdefault(int(j),np.zeros(len(val),'u1'))
     lab[val==j]|=1 if ax else 2
  for j,direction in yx.items():
   for h,side in enumerate(['all','xy','z','mixed']):
    q=tuple(pts[:,direction==h if h else direction>0])
    if not len(q[0]):continue
    r=dict(case=k,i=i,j=j,lo=min(i,j),hi=max(i,j),axis=side,n=len(q[0]),allowed='complete focal only')
    for label,u,v in [('own',normy,normz),('physical',y,z)]:
     bad=(u[q]>.25)&(v[q]<=.25)
     r[label]=int(bad.sum())
     for model,p in zip(['P','15','16'],P):
      ok=(p[0][b][q]>.85)&(p[1][b][q]<.50)
      r[model+'bc']=int(ok.sum())
      r[model+label]=int((bad&ok).sum())
    rows.append(r)
 return rows
test()
for k in V:
 p=G/(k+'.sides.json')
 if not p.exists():
  a=bycase(k)
  dump(p,a);print(k,len(a),flush=True)
table(G/'interfaces.csv',[it for k in V for it in read(G/(k+'.sides.json'))])
