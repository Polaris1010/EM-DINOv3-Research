from dispatch import *
from scoring import *
import math,gc
os.chdir(PF)
sys.path.insert(0,str(A/'source'))
import reference as ref
os.chdir(X)
def enc(o):
 if isinstance(o,(np.integer,np.floating)):return o.item()
 return str(o)
def pub(f,o):
 q=f.with_suffix('.partial')
 q.write_text(json.dumps(o,allow_nan=False,default=enc));q.replace(f)
def checks(v,r):
 for c in ['PQ','mSA','Dice','SQ','RQ','TP','FP','FN','bgFP','overlapping_FP','shared_count','fragment_FP','split_rate','merge_FN','split_FN','smallTP','smallN','pred','GT']:
  if r.get(c) not in (None,'') and c in v:assert abs(float(r[c])-v[c])<=1e-8,(c,r[c],v[c])
def hist(m,k,g,ok,sp):
 name=m+'_'+k
 out=X/'rows'/(name+'.json')
 if out.exists():return
 i0,i7=[read(A/'rows'/(ph+'_'+name+'.json')) for ph in ['R0','R7']]
 assert i0['gt']==i7['gt']==[ref.stamp(g),ref.stamp(ok)]
 d=ref.path14(m,k)
 assert read(d/'READY')['checkpoint']==read(X/'audit/weights.json')[m]
 sig=[ref.stamp(np.load(d/f'{j}.npy',mmap_mode='r')) for j in range(3)]
 assert sig==i0['prob']==i7['prob']
 water=np.zeros(g.shape,'i4')
 with np.load(A/'tmp/jobs'/(name+'.npz')) as z:water.ravel()[z['pos']]=z['id']
 assert ref.stamp(water)==i0['water']
 K=math.ceil(15e6/np.prod(sp))
 results=[]
 for r in i0['results']+i7['results']:
  if r['view']=='R7-V0':
   b,c,dd=[np.load(d/f'{j}.npy',mmap_mode='r') for j in range(3)]
   q,n=nd.label((b>.85)&(c<.5)&(dd>.25),np.ones((3,3,3)),output=np.int32)
   ref.drop(q,20)
   assert ref.stamp(q)==i0['strong']==i7['strong']
   u,_=nd.label((q>0)|((b>.90)&(c<.20)&(dd>.20)),np.ones((3,3,3)),output=np.int32)
   del b,c,dd
   lut=np.zeros(n+1,'i4')
   for a,t in zip(q,u):
    x=a>0;lut[a[x]]=t[x];t[~x]=0
   assert ref.stamp(u)==i7['marker']
   del q,u
   for a in water:a[:]=lut[a]
   assert ref.stamp(water)==i7['water']
  if r['view'].endswith('V15'):ref.drop(pr,K)
  else:
   pr=cc3d.connected_components(water,connectivity=6,out_dtype=np.uint32)
   assert ref.stamp(pr)==r['pre_filter']
   if m in ('H-16','IB-16') and (k in ('glycolytic_muscle','c_elegans') or k in ref.me):
    np.save(X/'pred'/(name+'_'+r['view']+'.npy'),pr)
  z,e=stat(*acc(g,pr,ok),K)
  checks(z,r);results.append(dict(r,**z,evidence=e))
 pub(out,dict(m=m,k=k,views=results,spacing=sp,gt=i0['gt'],prob=sig,origin='R14 verified',sha=sha(d/'READY')))
def base(m,k,g,ok,sp):
 out=X/'rows'/(m+'_'+k+'.json')
 if out.exists():return
 r=next((a for a in tab(Y/'external_3seed_by_volume.csv') if a['model']==m and a['view']=='native' and a['case']==k),{})
 if m==native[3]:
  d=T/'v78_ext_1226d/val'/('APG_'+k);f=d/'ids.npy'
  lock=sha(f)
  z,e=stat(*acc(g,np.load(f,mmap_mode='r'),ok),math.ceil(15e6/np.prod(sp)))
  z.update(evidence=e,pred_sha=lock);src=d/'READY'
 else:
  src=T/'v77_official_me2_cem'/['zs','ft','ais'][native.index(m)]/(k+'.json')
  data=read(src)
  z={c:data.get(c) for c in ['PQ3D','Dice3D','SQ','RQ','TP','FP','FN','mSA','rss','peak_gpu','seconds']+['SA'+str(i) for i in range(50,96,5)]}
  z.update(PQ=z.pop('PQ3D'),Dice=z.pop('Dice3D'),GT=z['TP']+z['FN'],pred=z['TP']+z['FP'])
  z['Recall']=z['TP']/z['GT']
  assert abs(mean(z['SA'+str(i)] for i in range(50,96,5))-z['mSA'])<1e-8
 checks(z,r)
 z.update(model=m,case=k,view='native')
 pub(out,dict(m=m,k=k,views=[z],spacing=sp,origin='native receipt' if m!=native[3] else 'native recount',sha=sha(src),src=src))
