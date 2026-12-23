from graph76 import *
import cc3d
from attribution import details
k=val[int(sys.argv[1])]
meta=next(i for i in read(D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json') if i['volume_id']==k)
g=zarr.open_group(str(B.parent/'MitoVerse_data'/meta['zarr']),mode='r')
sp=meta['spacing_zyx_nm']
assert 'mask' not in g and list(g.attrs['mitoverse']['voxel_nm'])[::-1]==sp
gt=g['mito'][:]
mask=np.load(R/'border_prews'/(k+'.npy'),mmap_mode='r')
fg,c,d,t=read(R/'bcd_internal_lock.json')['thresholds']
for name in [models[3],models[0],models[2],models[1]]:
 dest=A/(name+'_'+k+'.json')
 if dest.exists():continue
 b,edge,dist=[np.load(R/'internal'/name/k/(l+'.npy'),mmap_mode='r') for l in 'bcd']
 support=(b>t)&~mask
 seed=ndi.label((b>fg)&~mask&(edge<c)&(dist>d),structure=np.ones((3,3,3)),output=np.int32)[0]
 drop(seed,20)
 pred=cc3d.connected_components(bounded_bcd(dist,seed,support),connectivity=6,out_dtype=np.uint32)
 before=graph(gt,pred)
 threshold=math.ceil(15000000/np.prod(sp))
 drop(pred,threshold)
 q,s,mat,links=graph(gt,pred)
 old=read(R/'border_prews'/(name+'_'+k+'.json'))
 assert abs(old['PQ3D']-q['PQ3D'])<1e-7
 parts=list(components(s,mat,links))
 assert abs(sum(z['deficit'] for z in parts)+q['PQ3D']-1)<1e-7
 q.update(model=name,volume=k,before=before[0],groups=parts,**details(gt,pred,seed,support,s,links,before,sp))
 dump(dest,q)
 print(name,k,{x:q[x] for x in ('TP','FP','FN','zeroFP','partialFP','miss','overlapFN','no_seed','lost_match','PQ3D')},flush=True)
 del seed,pred,support

