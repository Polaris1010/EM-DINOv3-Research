from decode import *
A=Path(__file__).parent
lock=read(R/'bcd_internal_lock.json')
assert lock['volumes']==list(val)
key=val[int(sys.argv[1])]
row=next(x for x in read(D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json') if x['volume_id']==key)
g=zarr.open_group(str(B.parent/'MitoVerse_data'/row['zarr']),mode='r')
assert list(g.attrs['mitoverse']['voxel_nm'])[::-1]==row['spacing_zyx_nm'] and 'mask' not in g
truth=g['mito'][:]
def run(paths,name):
 dst=A/(name+'_'+key+'.json')
 if dst.exists():return
 ps=[np.load(p/(c+'.npy'),mmap_mode='r') for p,c in zip(paths,'bcd')]
 assert all(p.shape==truth.shape for p in ps)
 result=score(ps,lock['thresholds'],models[2],key,row['spacing_zyx_nm'],truth,None)
 result['model']=name
 dump(dst,result);print(name,key,result,flush=True)
if len(sys.argv)>2:
 d=Path(sys.argv[2]);run([d]*3,d.parent.name)
else:
 for bits in itertools.product((0,1),repeat=3):
  for other in (3,1,2):
   run([R/'internal'/models[i*other]/key for i in bits],f'D1_{other}_H'+''.join(map(str,bits)))
