import sys,os,time,json,inspect,tempfile,resource
from pathlib import Path
import numpy as np,torch
base=Path.cwd().parents[3]
mode,path,dz=sys.argv[1:];w=Path(path);tempfile.tempdir=path
im=np.load(w/'input.npy',mmap_mode='c')
t=time.time()
if mode=='ais':
 from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation,get_predictor_and_segmenter
 opts=dict(model_type='hvit_s_em_mito',device='cuda',ndim=3)
 p,s=get_predictor_and_segmenter(**opts,segmentation_mode='ais')
 if im.shape[-1]>=4096:opts.update(tile_shape=(512,512),halo=(64,64))
 print(opts,im.shape,flush=True)
 pred=automatic_instance_segmentation(p,s,im,**opts)
else:
 sys.path.extend([str(base.parent/'envs/meddinov3/lib/python3.11/site-packages'),str(base/'mitonet_v1_orthoplane_20261120')])
 import run as m
 spec=next(r for r in m.config()['runs'] if r['model']=='Official-MitoNet-v1')
 assert m.sha(Path(spec['checkpoint_path']))==spec['checkpoint_sha256']
 if mode=='ft':spec['checkpoint_path']=str(Path(__file__).parents[2]/'research/v77_official_me2_cem/ft_best.pt')
 kernel=max(1,min(5,2*int(20/float(dz))+1))
 fn=inspect.getsource(m.official).replace('ns["Engine3d"](mc)',f'ns["Engine3d"](mc,median_kernel_size={kernel},confidence_thr=0.5,min_size=500)')
 assert 'confidence_thr' in fn
 exec(fn,m.__dict__)
 engine,consensus,mc=m.official(spec)
 print('kernel',kernel,im.shape,engine.axes)
 trackers={axis:engine.infer_on_axis(im,axis)[1] for axis in engine.axes}
 pred,_,_=next(consensus(trackers,None,mc))
assert pred.shape==im.shape and pred.dtype.kind in 'ui'
(w/'cost.json').write_text(json.dumps(dict(seconds=time.time()-t,peak_gpu=torch.cuda.max_memory_reserved()/2**30,rss=resource.getrusage(0).ru_maxrss/2**20)))
np.save(w/'pred.npy',pred)
