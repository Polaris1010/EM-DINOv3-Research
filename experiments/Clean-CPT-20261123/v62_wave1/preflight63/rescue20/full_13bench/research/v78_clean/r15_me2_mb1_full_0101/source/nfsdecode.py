from large import *
def decode(m):
 assert os.environ['CUDA_VISIBLE_DEVICES']=='' and read(X/'audit/index64.json')['lib']==sha(ws._watershed_cy.__file__)
 d=X/'pred'/('py_'+m)
 ready=read(d/'READY')
 assert ready['m']==m and read(d/'engine.json')['ck']==read(X/'audit/weights.json')[m]
 hashes=[]
 for j in range(3):
  fn=d/f'{j}.npy'
  n=fn.stat().st_size-4*500*4096**2
  assert 0<n<4096
  with fn.open('rb') as f:hashes.append(hashlib.sha256(f.read(n)))
 b,c,dd=[np.load(d/f'{j}.npy',mmap_mode='r') for j in range(3)]
 size=(500,4096,4096)
 assert all(a.shape==size and a.dtype==np.float32 for a in (b,c,dd))
 mask=np.empty(size,bool);fg=np.empty(size,bool)
 for i in range(len(mask)):
  for h,a in zip(hashes,(b,c,dd)):h.update(memoryview(a[i]).cast('B'))
  mask[i]=(b[i]>.85)&(c[i]<.50)&(dd[i]>.25)
  fg[i]=b[i]>.5
 assert [h.hexdigest() for h in hashes]==ready['bcd']
 del b,c
 print(m,'fg',np.count_nonzero(fg),'raw',np.count_nonzero(mask))
 q,n=nd.label(mask,np.ones((3,3,3)),output=np.int32)
 ref.drop(q,20)
 assert n<2**31
 nn=np.count_nonzero(q);print('marker',nn,n)
 sparse(q,d/'strong.json')
 # budget the actual anonymous arrays + all resident pages of D + queue estimate
 del mask
 need=102.5+31.25+31.25+(int(np.count_nonzero(fg))*64+nn*8)/2**30
 assert budget()['safe']>need,(budget()['safe'],need)
 w=ref.bounded_bcd(dd,q,fg) if nn else np.zeros(size,np.int32)
 del fg
 print(m,'watershed')
 sparse(w,d/'water.json')
 a=cc(w);sparse(a,d/'R0-V0.json');del a
 mask=np.empty(size,bool)
 b,c=[np.load(d/f'{j}.npy',mmap_mode='r') for j in range(2)]
 for i in range(len(mask)):mask[i]=(q[i]>0)|((b[i]>.90)&(c[i]<.20)&(dd[i]>.20))
 u,_=nd.label(mask,np.ones((3,3,3)),output=np.int32)
 del mask,b,c,dd
 lut=np.zeros(n+1,'i4')
 for x,t in zip(q,u):
  i=x>0;lut[x[i]]=t[i];t[~i]=0
 for x,t in zip(q,u):
  assert np.array_equal(lut[x],t) and np.array_equal(t>0,x>0)
 np.save(d/'lut.npy',lut)
 h=ref.stamp(u);del u,q
 for a in w:a[:]=lut[a]
 wh=ref.stamp(w)
 a=cc(w);del w
 sparse(a,d/'R7-V0.json')
 ref.drop(a,math.ceil(15e6/(30*8*8)))
 sparse(a,d/'R7-V15.json')
 pub(d/'DECODE',dict(code=sha(__file__),R7water=wh,R7marker=h,nn=nn,lut=sha(d/'lut.npy'),xyz=True,parts={s:sha(d/(s+'.json')) for s in ['R0-V0','R7-V0','R7-V15','strong','water']}))
if __name__=='__main__':
 m=sys.argv[1];assert m in models
 execute('dec_'+m,250,lambda:decode(m))
