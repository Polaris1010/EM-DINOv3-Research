import sys,os,json,shutil,pickle,time,hashlib,csv,io,zipfile,concurrent.futures as cf
from pathlib import Path
X=Path(__file__).resolve().parent
D=X.parent.parent/'v76/ME2_official_dev_23_11'
sys.path.insert(0,str(D))
import revised_sources as src
from revised_sources import np,nib,fold,cases
from scipy import ndimage as nd
F=src.D
P=Path.cwd().parents[3]
B=Path('rescue20/bcd10k')
sys.path.append(str(P/'frontier_baselines_20261202/envs/nnunet/lib/python3.11/site-packages'))
old=Path('../bc_full2/nnUNet_preprocessed/Dataset962_BCFull').resolve()
new=X/'prepared'/old.name
dest=new/'nnUNetPlans_3d_fullres'
label=(B/'labels.py').read_text()
exec(label[label.index('def outline'):label.index('def case(')])
def run(k):
 import torch
 from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
 from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
 torch.set_num_threads(2)
 done=X/(k+'.ready.json')
 if done.exists():return
 imgs=src.check(k)
 raw,gt,*mask=[np.asanyarray(im.dataobj).transpose(2,1,0) for im in imgs]
 ok=mask[0]>0 if mask else np.ones(raw.shape,bool)
 assert gt.min()>=0 and ok.any()
 pm=PlansManager(str(new/'nnUNetPlans.json'));assert pm.transpose_forward==[0,1,2]
 props=dict(spacing=[float(x)*1e-6 for x in cases[k]['header_spacing_nm_zyx'].split('×')])
 a=raw[None].copy();a[0][~ok]=0
 im,_=DefaultPreprocessor(verbose=False).run_case_npy(a,None,props,pm,pm.get_configuration('3d_fullres'),json.loads((new/'dataset.json').read_text()))
 assert np.isfinite(im).all()
 size=im.shape[1:]
 coords=[a+np.minimum(b-a-1,((np.arange(n)+.5)*(b-a)/n).astype(int)) for (a,b),n in zip(props['bbox_used_for_cropping'],size)]
 ids=gt[np.ix_(*coords)].astype('i4'); valid=ok[np.ix_(*coords)]
 im[0][~valid]=0
 assert not (im[0][~valid]!=0).any()
 np.save(dest/(k+'.npy'),im)
 del im,a,raw,gt
 seg=np.lib.format.open_memmap(dest/(k+'_seg.npy'),'w+',dtype='i2',shape=(1,*size))[0]
 n,deg=build(ids,valid,seg);seg.flush()
 assert n>deg and np.array_equal(seg>=16384,valid)
 loc={1:[],2:[],(0,1,2,-1):[]}
 rng=np.random.RandomState(1234)
 for zz in range(0,size[0],16):
  sl=slice(zz,zz+16);t=seg[sl]
  for key,p in [(1,(t&12288)==4096),(2,(t&8192)!=0),((0,1,2,-1),valid[sl])]:
   ix=np.flatnonzero(p)
   if not len(ix):continue
   z,y,x=np.unravel_index(rng.choice(ix,min(len(ix),512),replace=False),p.shape)
   loc[key].append(np.stack([0*z,z+zz,y,x],1))
 for key,v in loc.items():
  pts=np.concatenate(v);loc[key]=pts[rng.permutation(len(pts))[:10000]]
 props['class_locations']=loc
 with open(dest/(k+'.pkl'),'wb') as fp:pickle.dump(props,fp)
 np.savez(dest/(k+'.npz'),unpacked_only=True)
 row=dict(case=k,shape=size,instances=n,valid=int(valid.sum()),split=cases[k]['split'])
 done.write_text(json.dumps(row));print(row,flush=True)

if __name__=='__main__':
 info=json.loads((X.parent/'DATA_MANIFEST.json').read_text())
 assert info['fold']==fold
 changed={r['case']for r in info['guard'] if int(r['valid'])!=500*512*512}
 assert changed=={'me2-pyra_'+a for a in ('train03','train04','train11','val01')},changed
 info.update(policy='Use official v24576012 validity mask, no extra erosion. Invalid inputs zeroed and targets ignored. Pyra center sampled from valid region or valid foreground.',repacked=sorted(changed))
 (X/'DATA_MANIFEST.json').write_text(json.dumps(info,indent=2))
 dest.mkdir(parents=True)
 orig=X.parent/'prepared'/old.name
 for file in orig.iterdir():
  if file.is_file():shutil.copyfile(file,new/file.name)
 for file in (orig/dest.name).iterdir():
  if not any(file.name.startswith(key) for key in changed):(dest/file.name).symlink_to(file)
 with cf.ProcessPoolExecutor(4)as pool:list(pool.map(run,sorted(changed)))
 assert len(list(dest.glob('*.npz')))==38
 (X/'OFFICIAL_READY').touch()
