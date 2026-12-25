from pathlib import Path
import sys,os,hashlib
sys.path.insert(0,os.getcwd())
import json, numpy as np, torch
pre=Path('../bc_full2/nnUNet_preprocessed/Dataset962_BCFull').resolve()
sys.path.append(str(Path.cwd().parents[3]/'frontier_baselines_20261202/envs/nnunet/lib/python3.11/site-packages'))
import zarr
from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
w=Path(__file__).parent;dest=w/'cos_inputs';dest.mkdir(exist_ok=True)
cases=json.loads((w/'cos_raw.json').read_text())
keep=[x for x in cases if sum(y['sha']==x['sha'] for y in cases)==1]
assert len(keep)==13
pm=PlansManager(str(pre/'nnUNetPlans.json'));assert pm.transpose_forward==[0,1,2]
for x in sorted(keep,key=lambda x:x['shape'][0]):
 p=dest/x['key'];p.mkdir(exist_ok=True)
 if (p/'ready').exists():continue
 g=zarr.open_group(str(Path.cwd().parents[4]/'MitoVerse_data'/x['path']),mode='r')
 raw=g['img'][:]
 assert hashlib.sha256(raw.tobytes()).hexdigest()==x['sha']
 props=dict(spacing=[8e-6]*3)
 im,_=DefaultPreprocessor(verbose=False).run_case_npy(raw[None],None,props,pm,pm.get_configuration('3d_fullres'),json.loads((pre/'dataset.json').read_text()))
 assert np.isfinite(im).all()
 np.save(p/'x.npy',im[0])
 (p/'props.json').write_text(json.dumps(props,default=lambda a:a.tolist()))
 print(x['key'],im.shape,flush=True)
 (p/'ready').touch()
with (dest/'queue.json').open('x') as f:json.dump(keep,f,indent=1)
