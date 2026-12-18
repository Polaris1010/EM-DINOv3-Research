"""Export the 12 training cases for fingerprinting. Add validation only after plans are frozen.
Run from an isolated working directory with a new output path. No GPU or training."""
import argparse,csv,json,ast,os,shutil,subprocess,sys
from pathlib import Path
import numpy as np
from scipy import ndimage as nd

def target(ids,valid):
    binary=((ids>0)&valid).astype(np.int16)
    k=np.array([1,0,-1])
    edges=(nd.correlate1d(binary,k,axis=1)!=0)|(nd.correlate1d(binary,k,axis=2)!=0)
    rim=nd.maximum_filter(edges,size=(1,7,7))
    out=np.where(binary,1,np.where(rim,2,0)).astype(np.uint8)
    out[(~valid)|((binary==0)&nd.maximum_filter(~valid,size=(1,9,9),mode='constant'))]=3
    return out

def main():
    import zarr,SimpleITK as sitk
    p=argparse.ArgumentParser()
    p.add_argument('metadir',type=Path,help='directory containing stage2_routeA_screen_20261215 and routeA_3dflow_20261215')
    p.add_argument('data',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    rows=list(csv.DictReader(Path(__file__).with_name('split_audit.csv').open()))
    manifest={x['volume_id']:x for x in json.loads((args.metadir/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text())}
    split=json.loads((args.metadir/'stage2_routeA_screen_20261215/splits_final.json').read_text())
    assert len(rows)==14 and len(split)==1
    for role,n in [('train',12),('val',2)]:
        names={x['volume'] for x in rows if x['role']==role}
        assert names==set(split[0][role]) and len(names)==n
    assert not set(split[0]['train'])&set(split[0]['val'])
    out=args.out.resolve()
    out.mkdir()
    for key in ('nnUNet_raw','nnUNet_preprocessed','nnUNet_results'):
        (out/key).mkdir()
        os.environ[key]=str(out/key)
    os.environ['nnUNet_n_proc_DA']='2'
    name='Dataset962_BCFull'
    raw=out/'nnUNet_raw'/name
    pre=out/'nnUNet_preprocessed'/name
    for sub in ['imagesTr','labelsTr']:(raw/sub).mkdir(parents=True)
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(2)
    for role in ['train','val']:
        for key in split[0][role]:
            row=next(r for r in rows if r['volume']==key)
            g=zarr.open_group(str(args.data/manifest[key]['zarr']),mode='r')
            xyz=g.attrs.asdict()['mitoverse']['voxel_nm']
            assert list(xyz)[::-1]==ast.literal_eval(row['zyx_nm'])
            shape=g['img'].shape
            assert shape==g['mito'].shape==ast.literal_eval(row['shape'])
            assert str('mask' in g)==row['mask']
            assert str(g['mito'].dtype)==row['label'] and str(g['img'].dtype)==row['dtype']
            if 'mask' in g:assert g['mask'].shape==shape
            hist=np.zeros(4,dtype=np.int64)
            maximum=0
            for sub,file in [('imagesTr',key+'_0000'),('labelsTr',key)]:
                buf=np.empty(shape,np.uint8)
                for i in range(0,len(buf),8):
                    sl=slice(i,i+8)
                    if sub=='imagesTr':buf[sl]=g['img'][sl]
                    else:
                        ids=g['mito'][sl]
                        maximum=max(maximum,int(ids.max()))
                        valid=g['mask'][sl]!=0 if 'mask' in g else np.ones(ids.shape,bool)
                        buf[sl]=target(ids,valid)
                        hist+=np.bincount(buf[sl].ravel(),minlength=4)
                im=sitk.GetImageFromArray(buf)
                im.SetSpacing(tuple(float(a)/1e6 for a in xyz))
                sitk.WriteImage(im,str(raw/sub/(file+'.nii.gz')))
                del buf,im
            print(role,key,xyz,shape,maximum,hist,flush=True)
            assert maximum>1 and hist[1]>0 and hist[2]>0
        ds=dict(channel_names={'0':'EM'},labels={'background':0,'interior':1,'boundary':2,'ignore':3},numTraining=12 if role=='train' else 14,file_ending='.nii.gz')
        (raw/'dataset.json').write_text(json.dumps(ds))
        if role=='train':
            subprocess.run([str(Path(sys.executable).with_name('nnUNetv2_plan_and_preprocess')),'-d','962','-c','3d_fullres','-np','1','-npfp','1','--verify_dataset_integrity'],check=True)
            shutil.copyfile(pre/'nnUNetPlans.json',out/'train_only_plan.json')
        else:
            shutil.copyfile(raw/'dataset.json',pre/'dataset.json')
            from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
            from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
            plans=PlansManager(str(pre/'nnUNetPlans.json'))
            config=plans.get_configuration('3d_fullres')
            assert config.preprocessor_class==DefaultPreprocessor
            for k in split[0]['val']:
                DefaultPreprocessor().run_case_save(str(pre/config.data_identifier/k),[str(raw/'imagesTr'/(k+'_0000.nii.gz'))],str(raw/'labelsTr'/(k+'.nii.gz')),plans,config,ds)
            assert (pre/'nnUNetPlans.json').read_bytes()==(out/'train_only_plan.json').read_bytes()
            (pre/'splits_final.json').write_text(json.dumps(split))
            print('EXPORT_COMPLETE',flush=True)
if __name__=='__main__':main()
