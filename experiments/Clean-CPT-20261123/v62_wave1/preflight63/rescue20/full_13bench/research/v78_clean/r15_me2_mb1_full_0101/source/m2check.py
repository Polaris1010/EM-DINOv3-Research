from apg import *
import tempfile
def install(storepath):
 import bioimage_py.segmentation.stitching as st
 orig=inspect.getsource(st._make_tile_store)
 key='np.zeros(store_shape, dtype="uint64")'
 assert orig.count(key)==1
 def mapped(shape):
  f=storepath/'tiles.npy'
  assert not f.exists()
  arr=np.lib.format.open_memmap(f,dtype=np.uint64,mode='w+',shape=shape)
  assert arr.flags.c_contiguous and arr[0].max()==arr[-1].max()==0
  print('M2',shape,arr.nbytes)
  return arr
 local=dict(vars(st),mapped=mapped)
 exec(orig.replace(key,'mapped(store_shape)'),local)
 st._make_tile_store=local['_make_tile_store']
 return dict(code=sha(st.__file__),file='tiles.npy',change='only np.zeros local halo store -> open_memmap uint64 C contiguous at new exclusive path')
def test(k):
 import torch
 m=X/'resources'/('m2_'+k);m.mkdir()
 spill=Path('/opt')/(X.name+'_eq_'+k);spill.mkdir(mode=0o700)
 tempfile.tempdir=str(spill)
 base=T/'v78_ext_1226d/val'/('APG_'+k)
 cfg=read(base/'parameters.json')
 im=np.load(base/'input.npy',mmap_mode='c')
 run,get,resolve,ref=api()
 kw=cfg['opts'];assert cfg['sha256']==ref['sha256'] and json.loads(json.dumps(resolve(im.shape,None,None,with_z_axis=True,embedding_path=None)))==cfg['tile'] and cfg['tile'][2]
 meta=install(spill)
 # storage path check with matching dtype on random and real-valued image pixels
 for name,r in [('random',np.random.default_rng(17).integers(0,2**55,(8,21,37),dtype=np.uint64)),('image',im[:3].astype('u8'))]:
  p=spill/(name+'.npy')
  a=np.lib.format.open_memmap(p,mode='w+',dtype=r.dtype,shape=r.shape);a[:]=r;a.flush();del a
  assert np.array_equal(r,np.load(p,mmap_mode='r'))
 start=time.time()
 p,s=get(**kw,segmentation_mode='apg')
 out=run(p,s,im,**kw)
 f=m/'ids.npy';np.save(f,out)
 save(m/'locked',dict(hash=sha(f),reference=sha(base/'ids.npy'),input=sha(base/'input.npy'),meta=meta,seconds=time.time()-start,config=cfg,seed=torch.initial_seed()))
 gt=np.load(base/'ids.npy',mmap_mode='r')
 assert out.shape==gt.shape
 eq=np.array_equal(gt,out)
 both=np.array_equal(gt>0,out>0)
 lookup=np.unique((gt.astype('u8')<<32)|out.astype('u8'))
 bijective=both and len(lookup)==len(np.unique(lookup>>32))==len(np.unique(lookup&4294967295))
 a=read(m/'locked')
 a.update(both=both,equal=eq,bijection=bijective,storage_hash=sha(spill/'tiles.npy'),nlabels=len(lookup),boundary=int(np.count_nonzero((out[3:-1:4]>0)&(out[3:-1:4]==out[4::4]))))
 save(m/'test',a)
 assert eq and bijective and a['boundary']>0
if __name__=='__main__':
 assert node=='98'
 acquire('1')
 for k in ['lucchi_pp','me2-stem_test01']:
  execute('M2_test_'+k,28,lambda:test(k))
