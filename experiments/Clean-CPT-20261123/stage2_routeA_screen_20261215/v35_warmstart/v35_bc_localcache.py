if __name__ == '__main__':
    """Bounded nnU-Net v2 pipeline test on one crop from each locked case."""
    import json,os,sys,subprocess
    from pathlib import Path
    import numpy as np, SimpleITK as sitk,zarr
    from scipy import ndimage as nd
    root=Path(__file__).resolve().parent
    work=root/'nnunet_bc_smoke';assert work.is_dir()
    stage=root.parent
    split=json.loads((stage/'splits_final.json').read_text())
    assert len(split)==1 and len(split[0]['train'])==12 and len(split[0]['val'])==2
    assert not set(split[0]['train'])&set(split[0]['val'])
    manifest={r['volume_id']:r for r in json.loads((stage.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text())}
    sp={'han24_neg0':[30,8,8],'han24_pos0':[30,8,8],'han24_pos2':[30,8,8],'jiang25_vol1':[40,15,15],'jiang25_vol2':[40,15,15]}
    for key in ('nnUNet_raw','nnUNet_preprocessed','nnUNet_results'):
        p=work/key;os.environ[key]=str(p)
    os.environ['nnUNet_n_proc_DA']='2'
    dataset='Dataset951_V35BCSmoke'
    raw=Path(os.environ['nnUNet_raw'])/dataset
    ds=json.loads((raw/'dataset.json').read_text())
    assert len(list((raw/'imagesTr').glob('*.nii.gz')))==14
    assert len(list((raw/'labelsTr').glob('*.nii.gz')))==14
    os.environ['nnUNet_n_proc_DA']='0'
    os.environ['nnUNet_results']=str(work/'nnUNet_results_localcache')
    import shutil,tempfile
    source=Path(os.environ['nnUNet_preprocessed'])/dataset
    local=Path(tempfile.mkdtemp(prefix='v35_bc_'))
    pre=local/dataset
    shutil.copytree(source,pre)
    os.environ['nnUNet_preprocessed']=str(local)
    config=pre/'nnUNetPlans_3d_fullres'
    for key in split[0]['train']+split[0]['val']:
        assert (config/(key+'.pkl')).is_file() and (config/(key+'.npz')).is_file(),key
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
    
    

