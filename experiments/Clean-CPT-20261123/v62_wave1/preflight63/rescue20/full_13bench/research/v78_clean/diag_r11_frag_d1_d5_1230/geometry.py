from core import *
from concurrent.futures import ProcessPoolExecutor
import cc3d,traceback
from skimage.morphology import skeletonize
A=Path(os.environ['out']);P=Path(os.environ['preD']);W=Path(os.environ['w'])/'attribution'
morph={(r['case'],int(r['id'])):r for r in csv.DictReader((W/'morphology.csv').open()) if r['case'] in V}
def cc(a):
 x,n=cc3d.connected_components(a,connectivity=26,return_N=True,out_dtype=np.uint32)
 return int(n),int((np.bincount(x.ravel())[1:]>=20).sum())
def go(k):
 assert k in V
 try:
  G=[];R=[]
  for seed in [16,15,17]:
   src=str(seed)+'_'+k
   tab={int(r['gt']):r for r in csv.DictReader((P/(src+'.csv')).open()) if r['arm']=='IB' and r['view']=='V0'}
   with np.load(P/('IB-'+src+'.npz')) as z:
    ii,g,b,c,d,s=[z[j] for j in ['ix','gt','b','c','d','seed']]
   if seed==16:
    with np.load(W/(k+'.npz')) as z:target=z['d']
    shape=target.shape;T=target.ravel()[ii].astype('f4')/4095;del target
    first=ii.copy()
   assert np.array_equal(ii,first)
   u,pos,num=np.unique(g,return_index=True,return_counts=True)
   for i,l,n in zip(u,pos,num):
    w=tab[int(i)]
    if seed!=16 and int(w['bulk'])==0:continue
    sl=slice(l,l+n)
    coords=np.array(np.unravel_index(ii[sl],shape));coords-=coords.min(1)[:,None]
    box=np.zeros(tuple(coords.max(1)+1),'u1')
    loc=np.ravel_multi_index(tuple(coords),box.shape)
    def numcc(mask):
     box.ravel()[loc]=mask;return cc(box)
    if seed==16:
     info=morph[k,i]
     assert int(info['n'])==n
     row=dict(case=k,gt=i,n=n,**{j:info[j] for j in ['complete','small','LM','LS','vol']})
     row['gtcc']=numcc(True)[0]
     # skeleton branch proxy at a fixed 2-voxel grid, require 3 arms after removing the immediate junction
     pts=coords//2
     thin=np.zeros(tuple(pts.max(1)+1),bool);thin[tuple(pts)]=1
     sk=skeletonize(thin,method='lee')>0
     jun=sk&(nd.convolve(sk.astype('i2'),np.ones((3,3,3),'i2'),mode='constant')>=4)
     parts=sk&~nd.binary_dilation(jun,structure=np.ones((3,3,3)))
     row['branch']=int(jun.any() and cc3d.connected_components(parts,connectivity=26).max()>=3 and row['gtcc']==1)
     for level in [20,25,30]:row['n'+str(level)],row['kept'+str(level)]=numcc(T[sl]>level/100)
     G.append(row)
    if int(w['bulk']):
     row={j:w[j] for j in ['case','seed','gt','n','tp','nmarker','reason','join_gt26','join_B','join_BC','join_D','join_BCD','cover1','cover2']}
     B=b[sl]>.85;BC=B&(c[sl]<.50)
     for tag,mask in [('GT',True),('B',B),('BC',BC),('BCD',BC&(d[sl]>.25)),('filtered',s[sl]>0),('D',d[sl]>.25)]:
      row[tag],row[tag+'20']=numcc(mask)
     row['first']=next((j for j in ['GT','B','BC','BCD','filtered'] if row[j]>=2),'none')
     row['path']='no_pair' if not w['join_B'] else next((j for j in ['gt26','B','BC','BCD'] if w['join_'+j]=='0'),'other')
     R.append(row)
   print('geom',k,seed,len(G),len(R),flush=True)
  table(A/(k+'.geom.csv'),G);table(A/(k+'.d1.csv'),R)
 except Exception:traceback.print_exc()
if __name__=='__main__':
 with ProcessPoolExecutor(6) as p:list(p.map(go,V))

