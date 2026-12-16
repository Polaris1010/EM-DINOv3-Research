"""Bounded nnU-Net v2 pipeline test on one crop from each locked case."""
import json,os,sys,subprocess
from pathlib import Path
import numpy as np, SimpleITK as sitk,zarr
from scipy import ndimage as nd
root=Path(__file__).resolve().parent
work=root/'nnunet_bc_smoke';work.mkdir()
stage=root.parent
split=json.loads((stage/'splits_final.json').read_text())
assert len(split)==1 and len(split[0]['train'])==12 and len(split[0]['val'])==2
assert not set(split[0]['train'])&set(split[0]['val'])
manifest={r['volume_id']:r for r in json.loads((stage.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text())}
sp={'han24_neg0':[30,8,8],'han24_pos0':[30,8,8],'han24_pos2':[30,8,8],'jiang25_vol1':[40,15,15],'jiang25_vol2':[40,15,15]}
for key in ('nnUNet_raw','nnUNet_preprocessed','nnUNet_results'):
    p=work/key;p.mkdir();os.environ[key]=str(p)
os.environ['nnUNet_n_proc_DA']='0'
dataset='Dataset951_V35BCSmoke'
raw=Path(os.environ['nnUNet_raw'])/dataset
for folder in ('imagesTr','labelsTr'):(raw/folder).mkdir(parents=True)
data=stage.parents[3]/'MitoVerse_data'
audit=[]
for role in ('train','val'):
    for k in split[0][role]:
        record=manifest[k];g=zarr.open_group(str(data/record['zarr']),mode='r')
        xyz=g.attrs.asdict()['mitoverse']['voxel_nm']
        zy=sp.get(k,record['spacing_zyx_nm'])
        assert (k in sp or record['verified']) and list(xyz)[::-1]==list(zy)
        shape=np.array(g['mito'].shape)
        size=np.minimum(shape,[24,96,96])
        candidates=[]
        for frac in (.25,.5,.75):
            z=int(shape[0]*frac)
            j=np.asarray(g['mito'][z])
            if 'mask' in g:j=np.where(g['mask'][z]!=0,j,0)
            pts=np.argwhere(j>0)
            if len(pts):
                y,x=pts[len(pts)//2]
                start=np.clip(np.array([z,y,x])-size//2,0,shape-size)
                sl=tuple(slice(int(a),int(a+n)) for a,n in zip(start,size))
                truth=np.asarray(g['mito'][sl])
                valid=np.asarray(g['mask'][sl])!=0 if 'mask' in g else np.ones(truth.shape,bool)
                candidates.append((int(((truth>0)&valid).sum()),sl,truth,valid,start))
        assert candidates,k
        _,sl,truth,valid,start=max(candidates,key=lambda x:x[0])
        binary=((truth>0)&valid).astype(np.int16)
        # Mirrors the released trainer's binary input, XY symmetric finite difference,
        # tsz_h=3 dilation, and retention of interior class 1.
        kx=np.array([1,0,-1]).reshape(1,1,3)
        ky=kx.reshape(1,3,1)
        ed=(nd.correlate(binary,kx,mode='reflect')!=0)|(nd.correlate(binary,ky,mode='reflect')!=0)
        rim=nd.maximum_filter(ed,size=(1,7,7),mode='reflect')
        label=np.where(binary>0,1,np.where(rim,2,0)).astype(np.uint8)
        # Exclude invalid voxels and the boundary computation's XY support around them.
        ignored=(~valid)|((binary==0)&nd.maximum_filter(~valid,size=(1,9,9),mode='constant'))
        label[ignored]=3
        for sub,name,arr in [('imagesTr',k+'_0000',np.asarray(g['img'][sl])),('labelsTr',k,label)]:
            im=sitk.GetImageFromArray(arr);im.SetSpacing(tuple(float(n)/1e6 for n in xyz))
            im.SetOrigin(tuple(float(a*n)/1e6 for a,n in zip(start[::-1],xyz)))
            sitk.WriteImage(im,str(raw/sub/(name+'.nii.gz')))
        audit.append(dict(case=k,role=role,spacing_zyx_nm=zy,crop_zyx=list(map(int,size)),start=list(map(int,start)),hist=np.bincount(label.ravel(),minlength=4).tolist()))
ds=dict(channel_names={'0':'EM'},labels={'background':0,'interior':1,'boundary':2,'ignore':3},numTraining=14,file_ending='.nii.gz')
(raw/'dataset.json').write_text(json.dumps(ds))
(work/'cases.json').write_text(json.dumps(audit,indent=2))
plan=Path(sys.executable).with_name('nnUNetv2_plan_and_preprocess')
subprocess.run([str(plan),'-d','951','-c','3d_fullres','-np','2','--verify_dataset_integrity'],check=True)
pre=Path(os.environ['nnUNet_preprocessed'])/dataset
(pre/'splits_final.json').write_text(json.dumps(split))
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
import torch
torch.cuda.reset_peak_memory_stats()
trainer=nnUNetTrainer(json.loads((pre/'nnUNetPlans.json').read_text()),'3d_fullres',0,ds,device=torch.device('cuda'))
trainer.num_epochs=1
trainer.num_iterations_per_epoch=2
trainer.num_val_iterations_per_epoch=1
trainer.run_training()
(work/'SMOKE_READY.json').write_text(json.dumps(dict(updates=2,validation_iterations=1,train=12,val=2,
    peak_gib=torch.cuda.max_memory_allocated()/2**30,spacing_units='mm in NIfTI, nm in cases.json',
    patch_size=list(map(int,trainer.configuration_manager.patch_size))),indent=2))
