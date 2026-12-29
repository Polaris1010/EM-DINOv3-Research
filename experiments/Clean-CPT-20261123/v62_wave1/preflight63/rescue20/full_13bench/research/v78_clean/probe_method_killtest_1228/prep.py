from official import *
W=Path(os.environ['w'])
def save(name,rows):
 with (W/name).open('w',newline='') as h:
  u=csv.DictWriter(h,fieldnames=list(rows[0]));u.writeheader();u.writerows(rows)
def raw(c):
 assert c in V
 return np.ascontiguousarray(np.asarray(nib.load(dev/Path(cases[c]['image']).name).dataobj).T)
def prep(c):
 if (W/(c+'.ready')).exists():return
 img=raw(c); mu=img.mean(dtype='d');sd=img.std(dtype='d');g,ok=gt(c);assert img.shape==g.shape
 del g
 rows=[]; tiles={};weights=[]
 for m in ('H-16','HM-16'):
  s,g,t,p,S,n=load(m,c,'V0');T={v:k for k,v in t.items()};K=s['K']
  r=np.load(D/f'{m}_{c}.ids.npz');pred=r['pred'];z=r['z'];b,x,d=probs(m,c)
  assert pred.shape==img.shape==b.shape
  ious=[]
  for j,sl in enumerate(nd.find_objects(pred),1):
   if sl is None:continue
   q=pred[sl]==j;N=q.sum();assert N==z[j]
   B0=b[sl][q];C=x[sl][q];L=d[sl][q]
   k=T.get(j,0);iou=p[j][k]/(N+n[k]-p[j][k]) if k else 0.;ious.append(iou)
   a=top(p[j]) if j in p else 0
   zz=(sl[0].stop-sl[0].start-1)//2
   if not q[zz].any():
    loc=np.where(q.any((1,2)))[0];zz=loc[np.argmin(abs(loc-zz))]
   zz+=sl[0].start
   y,h=[max(0,v.start-16) for v in sl[1:]]
   area=(zz,slice(y,sl[1].stop+16),slice(h,sl[2].stop+16))
   mask=pred[area]==j;ring=nd.maximum_filter(mask,33)&(pred[area]==0)
   if ok is not None:ring &= ok[area]
   for kind,u in enumerate((mask,ring)):
    Y,X=np.where(u);Y+=y;X+=h
    ids,f=np.unique(Y//16*10000+X//16,return_counts=True)
    for id0,num in zip(ids,f):
     ty,tx=divmod(id0,10000)
     ii=tiles.setdefault((zz,ty//12,tx//12),len(tiles))
     weights.append((len(rows),kind,ii,16*(2+ty%12)+2+tx%12,num))
   rows.append(dict(model=m,case=c,source=c[4:].split('_')[0],pred=j,vox=N,nm3=N*np.prod(np.array(cases[c]['header_spacing_nm_zyx'].split('×'),float)),keep=int(a>0),main=a,small=int(N<K),smallGT=int(a>0 and n[a]<K),tp=k,iou=iou,GT=s['GT'],smallN=sum(v<K for v in n.values()),smallTP=int(k>0 and n[k]<K),base=s['PQ'],B=B0.mean(),B90=np.percentile(B0,90),D=L.mean(),Dmax=L.max(),C=C.mean(),slice=zz,ring=ring.sum()))
  print(c,m,len(ious),len(T),s['PQ'],flush=True)
  assert len(ious)==s['pred'] and abs(2*sum(ious)/(len(ious)+s['GT'])-s['PQ'])<1e-7
 save(c+'.csv',rows)
 np.savez(W/(c+'.spec'),weights=weights,tiles=list(tiles))
 buf=np.lib.format.open_memmap(W/(c+'.npy'),mode='w+',shape=(len(tiles),256,256),dtype='f2')
 for (zz,yy,xx),ii in tiles.items():
  def ix(k,l):
   a=np.arange(k*192-32,k*192+224)%(2*l-2);return np.minimum(a,2*l-2-a)
  buf[ii]=(img[zz][np.ix_(ix(yy,img.shape[1]),ix(xx,img.shape[2]))].astype('f')-mu)/sd
 buf.flush();(W/(c+'.ready')).touch();print(c,len(tiles),'tiles')
def safe(c):
 try:prep(c)
 except:traceback.print_exc()
if __name__=='__main__':
 with ProcessPoolExecutor(8) as pool:list(pool.map(safe,V))

