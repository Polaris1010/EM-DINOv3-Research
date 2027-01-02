from hist import *
import skimage.segmentation._watershed as ws
from scipy.sparse.csgraph import connected_components
def audit64():
 assert np.dtype(np.intp).itemsize==8
 n=2**33+2048;pos=n-512
 x=np.zeros(n,'f8');m=np.zeros(n,'i1');y=np.zeros(n,'i4')
 m[pos-4:pos+5]=1;y[pos]=7
 ws._watershed_cy.watershed_raveled(x,np.array([pos],np.intp),np.array([-1,1],np.intp),m,np.array([1],np.intp),0.,y,False)
 assert (y[pos-4:pos+5]==7).all() and not y[1536]
def cc(a,step=12):
 # Each ID's 6-connected components, including all face contacts between slabs.
 out=np.empty(a.shape,np.uint32);n=0;edges=[]
 for j in range(0,len(a),step):
  s=slice(j,j+step)
  b,t=cc3d.connected_components(a[s],connectivity=6,out_dtype=np.uint32,return_N=True)
  assert n+t<2**32
  if n:np.add(b,n,out=b,where=b>0)
  if j:
   mask=(a[j]>0)&(a[j]==a[j-1])
   if mask.any():
    edges.append(np.unique((out[j-1][mask].astype('u8')<<32)|b[0][mask]))
  out[s]=b;n+=t;del b
 if edges:
  e=np.concatenate(edges)
  mat=csr_matrix((np.ones(len(e),'u1'),(e>>32,e&4294967295)),shape=(n+1,n+1))
  _,idx=connected_components(mat,directed=False)
  assert idx[0]==0
  for s in out:s[:]=idx[s]
 return out
def auditcc():
 for i in range(10):
  x=np.random.default_rng(i).integers(0,5,(37,35,31),dtype=np.int32)
  x[:,4:12,1:5]=2
  for step in [1,3,12]:
   assert np.array_equal(cc(x,step),cc3d.connected_components(x,connectivity=6,out_dtype=np.uint32))
def sparse(a,f):
 folder=f.parent/f.stem;folder.mkdir(exist_ok=True)
 rows=[]
 for j in range(0,len(a),16):
  sl=a[j:j+16];v=np.flatnonzero(sl)
  fn=folder/f'{j}.npz'
  if not fn.exists():
   with fn.with_suffix('.part').open('wb') as h:np.savez(h,ix=v,ids=sl.ravel()[v])
   fn.with_suffix('.part').replace(fn)
  rows.append((j,sha(fn)))
 pub(f,dict(shape=a.shape,dtype=a.dtype.str,sha=ref.stamp(a),parts=rows))
def restore(f):
 h=read(f);a=np.zeros(h['shape'],h['dtype'])
 for j,s in h['parts']:
  fn=f.parent/f.stem/f'{j}.npz';assert sha(fn)==s
  with np.load(fn) as t:a[j:j+16].reshape(-1)[t['ix']]=t['ids']
 assert ref.stamp(a)==h['sha']
 return a
if __name__=='__main__':
 audit64();auditcc();print('pass')
 pub(X/'audit/index64.json',dict(address=2**33+1536,cc3d_slab_cases=30,lib=sha(ws._watershed_cy.__file__)))
