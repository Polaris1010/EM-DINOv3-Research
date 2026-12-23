from regions import *
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
def work(file):
 out=A/'matchset'/(file.stem+'.json')
 if out.exists():return
 ref=np.load(file)
 a,b=ref['on'],ref['off']
 gt=ref['gt']
 on,off=expit(a),expit(b)
 cut=read(R/'bcd_internal_lock.json')['thresholds']
 t=ref['lab']
 y=np.stack([(t&4096)>0,(t&8192)>0,(t&4095)/4095])
 support=(on[0]>.5)|(off[0]>.5)
 cc,n=ndi.label(support,np.ones((3,3,3)))
 valid=(gt>0)&support
 cols=int(gt.max()+1)
 idx=np.unique(cc[valid].astype('i8')*cols+gt[valid])
 r,c=idx//cols,idx%cols+n
 _,lab=connected_components(csr_matrix((np.ones(len(idx)),(r,c)),shape=(n+cols,n+cols)),directed=False)
 group=np.where(support,lab[cc],np.where(gt>0,lab[gt+n],-1))+1
 border=set(faces(group))
 rows=[]
 for i,box0 in enumerate(ndi.find_objects(group),1):
  if not box0 or i in border:continue
  keep=group[box0]==i
  field=on[(slice(None),)+box0].copy()
  base=off[(slice(None),)+box0].copy()
  field[0][~keep]=base[0][~keep]=0
  if (field[0]>.5).sum()+(base[0]>.5).sum()<20:continue
  target=np.where(keep,gt[box0],0)
  # predicted candidate only: largest branch disagreement within prediction support
  score=np.abs(field-base).mean(0)
  pos=np.unravel_index((score*(support[box0]&keep)).argmax(),keep.shape)
  center=tuple(int(s.start+p) for s,p in zip(box0,pos))
  local=box(pos,[5,12,12],keep.shape)
  q=(slice(None),)+local
  hybrid=field.copy()
  h=keep[local] & support[box0][local]
  hybrid[q][:,h]=base[q][:,h]
  if not h.any():continue
  u=inspect(target,field,cut,ref['sp']);v=inspect(target,hybrid,cut,ref['sp'])
  rows.append(describe(ref,a,b,y,box0,center,q,h,u,v))
 dump(out,rows)
 print(file.name,len(rows),flush=True)

