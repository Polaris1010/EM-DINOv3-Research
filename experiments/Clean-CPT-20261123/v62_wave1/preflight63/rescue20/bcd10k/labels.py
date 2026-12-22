from pathlib import Path
import os,json,pickle,time,shutil,sys
import numpy as np,zarr
from scipy import ndimage as nd
from concurrent.futures import ProcessPoolExecutor
root=Path(__file__).resolve().parent
pre=Path('../bc_full2/nnUNet_preprocessed/Dataset962_BCFull').resolve()
old=pre/'nnUNetPlans_3d_fullres'
new=root/'prepared'/pre.name
dest=new/old.name
split=json.loads((pre/'splits_final.json').read_text())[0]
meta={x['volume_id']:x for x in json.loads(Path('../../routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text())}
def outline(ids,valid):
    rim=np.zeros_like(valid);contact=np.zeros_like(valid)
    for a in range(3):
        l=tuple(slice(None,-1) if i==a else slice(None) for i in range(3))
        r=tuple(slice(1,None) if i==a else slice(None) for i in range(3))
        diff=(ids[l]!=ids[r])&valid[l]&valid[r]
        rim[l]|=diff;rim[r]|=diff
        diff&=(ids[l]>0)&(ids[r]>0)
        contact[l]|=diff;contact[r]|=diff
    return rim,contact
def build(ids,valid,out):
    ids[~valid]=0
    for z in range(0,len(ids),16):
        s=slice(max(0,z-1),z+17);t=slice(z,z+16);i=z-s.start
        rim,contact=outline(ids[s],valid[s])
        out[t]=((valid[t].astype(np.int16)*4+2*rim[i:i+16]+(ids[t]>0))*4096)
        out[t][contact[i:i+16]]+=1
    count=zero=0
    for k,box in enumerate(nd.find_objects(ids),1):
        if box is None: continue
        count+=1
        v=out[box];m=ids[box]==k
        d=nd.distance_transform_edt(np.pad(m,1))[1:-1,1:-1,1:-1]
        d[(v&1)!=0]=0
        mx=d.max()
        if mx==0:zero+=1
        v[m]=(v[m] & -4096)+np.rint(4095*d[m]/max(1,mx)).astype(np.int16)
    return count,zero
def case(key):
    t=time.time()
    path=dest/(key+'_seg.npy')
    if (root/(key+'.json')).exists() and path.exists():return
    oldseg=np.load(old/path.name,mmap_mode='r')[0]
    props=pickle.load(open(old/(key+'.pkl'),'rb'))
    g=zarr.open_group(str(Path.cwd().parents[4]/'MitoVerse_data'/meta[key]['zarr']),mode='r')
    assert tuple(g['mito'].shape)==tuple(props['shape_before_cropping'])
    size=oldseg.shape
    print('start',key,size,flush=True)
    iz,iy,ix=[a+np.minimum(b-a-1,((np.arange(n)+.5)*(b-a)/n).astype(int)) for (a,b),n in zip(props['bbox_used_for_cropping'],size)]
    assert np.dtype(g['mito'].dtype).kind in 'iu'
    ids=np.empty(size,np.int32);valid=np.empty(size,bool)
    for z in range(0,len(iz),24):
        s=slice(z,z+24);zz=iz[s];block=slice(zz[0],zz[-1]+1)
        pick=np.ix_(zz-zz[0],iy,ix)
        ids[s]=g['mito'][block][pick]
        valid[s]=(oldseg[s]!=3)&(oldseg[s]>=0)
        if 'mask' in g: valid[s]&=g['mask'][block][pick]>0
    assert ids.min()>=0 and ids.max()<10000000
    tmp=path.with_suffix('.partial')
    out=np.lib.format.open_memmap(tmp,'w+',dtype=np.int16,shape=(1,*size))[0]
    n,deg=build(ids,valid,out)
    out.flush();del out
    check=np.load(tmp,mmap_mode='r')[0]
    nt=hit=err=0
    peak=np.zeros(int(ids.max())+1,np.int16)
    for z in range(0,len(ids),24):
        s=slice(z,z+24);u=ids[s];v=check[s]
        assert np.all((v>=16384)==valid[s]) and np.all(((v&4096)!=0)==(u>0))
        assert not np.any((v&4095)[u==0])
        fg=u>0
        np.maximum.at(peak,u[fg],v[fg]&4095)
        if key in split['val']:
            ext=slice(max(0,z-1),z+25);i=z-ext.start
            # Independent six-neighbour test using local extrema among positive IDs.
            x=ids[ext];hi=nd.maximum_filter(x,footprint=nd.generate_binary_structure(3,1))
            lo=nd.minimum_filter(np.where(x>0,x,np.iinfo(np.int32).max),footprint=nd.generate_binary_structure(3,1))
            c=fg&(hi[i:i+24]!=lo[i:i+24])
            nt+=int(c.sum());hit+=int(np.sum((v[c]&8192)>0));err+=int(np.sum((v[c]&4095)>0))
    assert np.sum(peak==4095)==n-deg and n>deg
    row=dict(volume=key,shape=size,instances=n,contact_only=deg,centers_d1=int((peak==4095).sum()),contact_voxels=nt,C_hits=hit,C_coverage=hit/nt if nt else None,D_contact_nonzero=err,seconds=round(time.time()-t,1))
    print('SANITY',row,flush=True)
    if key in split['val']:assert nt and hit==nt and err==0
    tmp.rename(path)
    for ext in ('.npy','.npz','.pkl'):
        f=old/(key+ext)
        assert f.is_file()
        if not (dest/f.name).exists():(dest/f.name).symlink_to(f)
    (root/(key+'.json')).write_text(json.dumps(row))
if __name__=='__main__':
    assert len(split['train'])==12 and set(split['val'])=={'jiang25_vol2','muller21_high_c1'}
    assert json.loads((pre/'nnUNetPlans.json').read_text())['transpose_forward']==[0,1,2]
    dest.mkdir(parents=True,exist_ok=True)
    for file in pre.glob('*.json'):
        if not (new/file.name).exists():shutil.copyfile(file,new/file.name)
    x=np.zeros((9,11,14),np.int32);x[1:8,1:10,1:7]=1;x[1:8,1:10,7:12]=3
    v=np.ones_like(x,bool);v[0]=False
    o=np.empty_like(x,np.int16);assert build(x,v,o)==(2,0)
    assert not o[0].any() and np.all(o[1:8,1:10,6:8]==28672)
    print('synthetic PASS, label format 4096*(4*valid+2*C+B)+round(4095*D)',flush=True)
    with ProcessPoolExecutor(6) as pool:list(pool.map(case,split['val']+split['train']))
    print('PASS 14/14',flush=True)
    (root/'LABELS_READY').touch(exist_ok=False)
