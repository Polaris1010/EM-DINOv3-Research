from plan import *
import cc3d
D=U/'abba'/'paths'
D.mkdir(exist_ok=True)
def run1(m,k,j):
 path=root(m,k,j)
 a=read(result(m,k,j))
 g,v=gt(k)
 b,c,d=[np.load(path/f'{i}.npy',mmap_mode='r') for i in range(3)]
 core=(b>.85)&(c<.50)&(d>.25)
 lab=cc3d.connected_components(core,connectivity=26)
 keep=np.bincount(lab.ravel())>=20;keep[0]=False
 core=keep[lab]&v
 del lab
 seen=set(np.unique(g[core]))
 pairs={tuple(map(int,p.split('_'))) for p in a['interfaces']}
 shared=set(map(tuple,a['post']['shared_pairs']))
 need=shared & pairs
 direct=set();bg=defaultdict(set)
 if need:
  top=int(g.max())+1
  obj=cc3d.connected_components(core&(g==0),connectivity=26,out_dtype=np.uint32)
  for z in range(len(g)):
   mask=obj[z]>0
   obj[z][mask]+=top
   obj[z][~mask]=np.where(core[z],g[z],0)[~mask]
  for i,l in cc3d.region_graph(obj,connectivity=26):
   i,l=sorted((int(i),int(l)))
   if i==0 or i>=top:continue
   if l<top:direct.add((i,l))
   else:bg[i].add(l)
  del obj
  lab=cc3d.connected_components(core,connectivity=26)
  owners=defaultdict(set)
  for z in range(len(g)):
   mask=core[z]&(g[z]>0)
   labels=np.unique((g[z][mask].astype('int64')<<32)|lab[z][mask])
   for y in labels:owners[int(y>>32)].add(int(y&4294967295))
  del lab
 rows=[]
 for i,l in sorted(pairs):
  if not {i,l}<=seen:state='missing_core'
  elif (i,l) not in shared:state='no_path_at_fixed_gate'
  elif not owners[i]&owners[l]:state='invalid_region_only'
  elif (i,l) in direct:state='direct'
  elif bg[i]&bg[l]:state='background_bypass'
  else:state='requires_third_ID'
  rows.append([i,l,state])
 dump(D/(key(m,k,j)+'.json'),dict(key=a['info']['key'],paths=rows))
 print(k,m,j,len(rows),flush=True)
if __name__=='__main__':
 tasks=[(m,k,j) for k in V for j in phases for m in ['P','15','16']]
 if host()=='99':tasks.reverse()
 while True:
  pending=False
  for m,k,j in tasks:
   if (D/(key(m,k,j)+'.json')).exists():continue
   pending=True
   if not result(m,k,j).exists() or mem()<180:continue
   try:guard('path7_'+key(m,k,j))
   except FileExistsError:continue
   run1(m,k,j)
   break
  else:
   if not pending:break
   timewait(40)
