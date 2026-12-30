from internal11 import *
from concurrent.futures import ProcessPoolExecutor
root=Path(os.environ['out'])
past=Path(os.environ['preD'])
refs={(r['model'],r['case'],r['variant']):r for r in csv.DictReader((Y/'internal_3seed_by_volume.csv').open()) if r['case'] in V}
def replay(m,k):
 name=m+'_'+k
 assert k in V and m in ['IB-15','IB-16','IB-17','H-15','H-16','H-17']
 base=Y if m.endswith('-17') else E if m=='H-15' else Q if m=='H-16' else W
 path=base/'cache'/name;anc=read(past/(name+'.json'))
 b,c,d=[np.load(path/f'{i}.npy',mmap_mode='r') for i in range(3)]
 assert read(path/'ready')['sha']==anc['sha']
 cand=(b>.85)&(c<.50);fg=b>.50
 gt,ok=core.gt(k);K=math.ceil(15e6/spacing(k).prod())
 assert K==anc['K']
 assert gt.size<2**32
 ix=np.flatnonzero((gt>0)&ok)
 gi=gt.ravel()[ix].astype(np.int64);g=dict(zip(*np.unique(gi,return_counts=True)))
 g={int(i):int(v) for i,v in g.items()}
 del gt
 small={j for j,n in g.items() if n<K};full=ok.all()
 def pairs(a):
  v=a.ravel()[ix];fg0=v>0
  e,cnt=np.unique((gi[fg0]<<32)+v[fg0],return_counts=True)
  return {(int(h>>32),int(h&4294967295)):int(w) for h,w in zip(e,cnt)}
 def score(pred,view,t,ns,sh,extra):
  vs=gsize(pred)
  vv=vs if full else np.bincount(pred[ok],minlength=len(vs))
  keep=vs>0;keep[0]=False
  if view=='C2b':
   sums=np.zeros(len(vs))
   for z,bb in zip(pred,b):
    mask=z>0;sums+=np.bincount(z[mask],weights=bb[mask],minlength=len(vs))
   keep&=~((vs<K)&(sums<.8*vs))
  pp={int(j):int(vv[j]) for j in np.nonzero(keep&(vv>0))[0]}
  h={ij:cnt for ij,cnt in pairs(pred).items() if ij[1] in pp}
  n=len(pp)+len(g);hit=matching(g,pp,h,50)
  sa=[]
  for tt in range(50,96,5):
   a=len(matching(g,pp,h,tt));sa.append(a/(n-a))
  pq=2*sum(f for _,f in hit.values())/n
  row=dict(model=m,case=k,view=view,t=t,GT=len(g),smallN=len(small),smallTP=len(small&hit.keys()),PQ=pq,mSA=float(np.mean(sa)),TP=len(hit),FP=len(pp)-len(hit),FN=len(g)-len(hit),bgFP=len(pp)-len({j for i,j in h}),shared=sh/len(g),multi=ns,**extra)
  dest=root/(name+'_'+str(t)+'_'+view+'.result')
  if t==.25:
   ref=refs[m,k,view]
   for key in ['PQ','mSA','TP','FP','FN','bgFP','shared']:assert abs(row[key]-float(ref[key]))<1e-9,(m,k,key,row[key],ref[key])
  if not dest.exists():dump(dest,row)
 for t in [.25,.30,.325,.35,.40]:
  if (root/(name+'_'+str(t)+'_V0.result')).exists() and (t!=.25 or m.startswith('H') or (root/(name+'_oracle_C2b.result')).exists()):continue
  labels=cc3d.connected_components(cand&(d>t),connectivity=26,out_dtype=np.uint32)
  sizes=gsize(labels);lut=np.arange(len(sizes),dtype=np.int32);lut[sizes<20]=0
  for i in range(len(labels)):labels[i]=lut[labels[i]]
  idx=defaultdict(list);rev=defaultdict(list)
  for i,j in pairs(labels):idx[i].append(j);rev[j].append(i)
  ns=sum(len(q)>1 for q in idx.values());sh=len(set(i for q in rev.values() if len(q)>1 for i in q))
  for mode in ([t,'oracle'] if m.startswith('IB') and t==.25 else [t]):
   if mode=='oracle':
    remap=np.arange(len(lut),dtype=np.int32);changed=ng=0
    for i,js in idx.items():
     own=[j for j in js if len(rev[j])==1]
     if len(own)>1:
      remap[own]=min(own);changed+=len(own)-1;ng+=1
    for z in labels:z[:]=remap[z]
    extra=dict(merged=changed,affected=ng)
   else:extra=dict(merged=0,affected=0)
   water=bounded_bcd(d,labels,fg)
   pred=cc(water)
   score(pred,'V0',mode,ns,sh,extra)
   if t==.25 and m.startswith('IB'):
    vs=gsize(water);okid=vs>=64
    for z,j in zip(pred,water):z[~okid[j]]=0
    score(pred,'C2b',mode,ns,sh,extra)
   del water,pred
  del labels
  print('OK',name,t,time.time(),flush=True)
def job(j):
 try:
  while int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])<130*1024**2:time.sleep(10)
  replay(*j)
 except Exception:print('ERROR',j,traceback.format_exc(),flush=True)
 finally:gc.collect()
if __name__=='__main__':
 # spread larger volumes across lanes
 kk=sorted(V,key=lambda k:-np.prod(read(past/('IB-16_'+k+'.json'))['shape']))
 order=[kk[i] for i in (0,9,2,7,4,1,8,3,6,5,10)]
 jobs0=[(m,k) for m in ['IB-16','IB-17','IB-15','H-16','H-17','H-15'] for k in order]
 with ProcessPoolExecutor(int(sys.argv[1])) as pool:list(pool.map(job,jobs0))
