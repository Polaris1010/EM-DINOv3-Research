from work import *
def diag(c):
 g,ok=gt(c)
 if ok is None:ok=np.ones_like(g,bool)
 y=np.empty_like(g,dtype='i2')
 build(g,ok,y)
 # GT-D>0.5 core, disjoint original GT IDs
 core=(y&4095)>2047
 del y
 boxes=nd.find_objects(g)
 rows=[]
 for m in ['H-16','HM-16','PH-16']:
  d=np.load(B/'cache'/(m+'_'+c)/'2.npy')
  for i,sl in enumerate(boxes,1):
   if sl is None:continue
   q=(g[sl]==i)&core[sl]
   if not q.any():continue
   v=np.where(q,d[sl],-1);w=v[q]
   # within-ID core value histogram; don't count a weak shoulder as evidence
   h=np.histogram(w,bins=20,range=(0,1))[0]
   peaks=[j for j in range(20) if (j==0 or h[j]>h[j-1]) and (j==19 or h[j]>=h[j+1]) and h[j]>0]
   def count(x):return nd.label(x,np.ones((3,3,3)))[1]
   rows.append(dict(case=c,model=m,id=i,N=len(w),coreGTCC=count(q),gateCC=count(v>.25),peakCC=count((v>.25)&(v==nd.maximum_filter(v,3))),p50=float(np.median(w)),passD=float((w>.25).mean()),histPeaks=len(peaks),hist=' '.join(map(str,h))))
  print(c,m,time.ctime())
 save(c+'.cores.csv',rows)
with ProcessPoolExecutor(9) as pool:list(pool.map(diag,V))

