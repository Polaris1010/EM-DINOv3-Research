from core import *
G=U/'abba'
rng=np.random.default_rng(20261227)
for k in V:
 g,ok=gt(k);p=props(k);s=np.array(img(k).shape)
 box=p['bbox_used_for_cropping']
 inds=[a+np.minimum(b-a-1,((np.arange(n)+.5)*(b-a)/n).astype(int)) for (a,b),n in zip(box,s)]
 zlist=rng.permutation(s[0]-3)
 rows=[];rejected=Counter();win=[];used=set()
 for z in zlist:
  if len(win)==(8 if 'pyra' in k else 32):break
  mid=int(rng.integers(1,3))
  a=g[inds[0][z+mid]][np.ix_(*inds[1:])]
  v=ok[inds[0][z+mid]][np.ix_(*inds[1:])]
  y,x=np.nonzero((a>0)&v)
  core=(y>24)&(x>24)&(y<s[1]-24)&(x<s[2]-24)
  if not core.any():rejected['no valid fg']+=1;continue
  # sample near real ID changes when available
  touch=(nd.maximum_filter(a,size=3)>a)&(a>0)
  ix=np.flatnonzero(core&touch[y,x])
  j=rng.choice(ix if len(ix) else np.flatnonzero(core))
  oy=int(np.clip((y[j]-96)//16*16,0,(s[1]-200)//16*16));ox=int(np.clip((x[j]-96)//16*16,0,(s[2]-200)//16*16))
  Y=inds[1][oy:oy+192];X=inds[2][ox:ox+192]
  data=g[np.ix_(inds[0][z:z+4],Y,X)];vv=ok[np.ix_(inds[0][z:z+4],Y,X)]
  common=vv.all(0);common[:16]=False;common[:,:16]=False;common[176:]=False;common[:,176:]=False
  if not common.any():rejected['invalid context']+=1;continue
  batch=[]
  for t in (1,2):
   ids=data[t]
   local=nd.uniform_filter(((ids>0)&vv[t]).astype(float),size=15)
   for dy,dx in [(1,0),(0,1)]:
    y,x=np.nonzero((ids>0)&common)
    m=common[y+dy,x+dx]&(ids[y+dy,x+dx]>0)&((Y[y+dy]-Y[y]+X[x+dx]-X[x])==1)
    y,x=y[m],x[m]
    same=ids[y,x]==ids[y+dy,x+dx]
    strata=(local[y,x]*5).astype(int)

    for h in np.unique(strata):
     cand=[]
     for b in [True,False]:
      sub=rng.permutation(np.flatnonzero((strata==h)&(same==b)))
      sel=[]
      for l in sub:
       token=(int(inds[0][z+t]),int(Y[y[l]]),int(X[x[l]]),dy)
       if token not in used:sel.append((l,token))
       if len(sel)==12:break
      cand.append(sel)
     n=min(map(len,cand))
     for group in cand:
      for l,token in group[:n]:
       used.add(token);a1,a2=int(y[l]),int(x[l])
       id0=int(ids[a1,a2]);id1=int(ids[a1+dy,a2+dx])
       nx=data[t+1]==id0
       drift=not nx[a1,a2] and nx[max(0,a1-8):a1+9,max(0,a2-8):a2+9].any()
       batch.append([len(win),t,a1,a2,dy,dx,int(not same[l]),min(id0,id1),max(id0,id1),h,int(drift),int(not nx.any()),*token[:3]])
  if batch:
   win.append([int(z),oy,ox]);rows.extend(batch)
  else:rejected['no matched contact']+=1
 np.savez_compressed(G/(k+'.npz'),queries=np.array(rows,dtype='i8').reshape(-1,15),windows=np.array(win,dtype='i8').reshape(-1,3),Z=inds[0],Y=inds[1],X=inds[2])
 dump(G/(k+'.json'),dict(case=k,n=len(win),queries=len(rows),rejected=dict(rejected),spacing=spacing(k),effective=spacing(k)*np.array(p['shape_after_cropping_and_before_resampling'])/s))
 print(time.ctime(),k,len(win),len(rows))
