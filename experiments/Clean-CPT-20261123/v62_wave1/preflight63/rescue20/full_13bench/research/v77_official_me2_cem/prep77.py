import sys,os,json,shutil,pickle,time,hashlib,csv,io,zipfile,concurrent.futures as cf
from pathlib import Path
X=Path(__file__).resolve().parent
D=X.parent/'v76/ME2_official_dev_23_11'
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
 if 'pyra' in k and not ok.all():
  # Protect the source footprint of interpolation around invalid samples.
  safe=nd.minimum_filter(ok,size=9,mode='nearest')
  valid &= safe[np.ix_(*coords)]
 im[0][~valid]=0
 np.save(dest/(k+'.npy'),im.astype('f4',copy=False))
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
 assert (F/'SHA_SHAPE_AFFINE_102.PASS').exists() and json.loads((F/'splits_final.json').read_text())[0]==fold
 checks=json.loads((F/'verification_102_retry24.json').read_text());assert checks['files']==102 and not checks['errors']
 guard=list(csv.DictReader(open(F/'guard_verified.csv')))
 assert len(guard)==17 and all(int(r['guard_overlap'])==int(r['roi_overlap'])==int(r['rule_error'])==0 for r in guard)
 assert {r['case']for r in guard}=={k for k in cases if 'pyra' in k}
 tt={r['case_id']for r in csv.DictReader(io.StringIO(src.z.read('case_manifest.csv').decode('utf-8-sig'))) if r['split']=='test'}
 assert len(tt)==11 and not tt.intersection(cases) and not set(fold['train']).intersection(fold['val'])
 import cem
 assert len(cem.items)==20447 and set(cem.groups).isdisjoint(cem.m['validation'])
 assert all((cem.src/g/t/n).is_file() for g,n in [cem.items[j]for j in cem.order] for t in ('images','masks'))
 info=dict(fold=fold,excluded_test=sorted(tt),guard=guard,version=24576012,seed=20261015,cem_n=len(cem.items),cem_order_sha256=hashlib.sha256(json.dumps([cem.items[j]for j in cem.order]).encode()).hexdigest(),policy='full augmented source bbox must be valid for Pyra train; held out voxels zeroed before normalization')
 print('verified',len(cases),len(guard),info['cem_order_sha256'])
 dest.mkdir(parents=True,exist_ok=True)
 for name in ['nnUNetPlans.json','dataset_fingerprint.json']:shutil.copyfile(old/name,new/name)
 ds=json.loads((old/'dataset.json').read_text());ds['numTraining']=38
 (new/'dataset.json').write_text(json.dumps(ds));(new/'splits_final.json').write_text(json.dumps([fold]))
 (X/'DATA_MANIFEST.json').write_text(json.dumps(info,indent=2))
 with cf.ProcessPoolExecutor(3) as pool:list(pool.map(run,sorted(cases,key=lambda k:-int(cases[k]['z'])*int(cases[k]['x'])*int(cases[k]['y']))))
 assert len(list(X.glob('me2-*.ready.json')))==38
 (X/'LABELS_READY').touch()
