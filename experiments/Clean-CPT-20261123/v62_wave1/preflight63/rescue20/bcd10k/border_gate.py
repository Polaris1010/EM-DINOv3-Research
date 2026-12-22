from decode import *
import sys,concurrent.futures,hashlib
O=R/'border_prews'
lock=read(R/'bcd_internal_lock.json')
def mask2(x):
    z=x==0
    if not (z[0].any() or z[-1].any() or z[:,0].any() or z[:,-1].any()):return np.zeros_like(z)
    return ~ndi.binary_fill_holes(~z,structure=ndi.generate_binary_structure(2,1))
def evaluate(job):
    n,k=job
    dest=O/(n+'_'+k+'.json')
    if dest.exists():return read(dest)
    row=next(x for x in read(D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json') if x['volume_id']==k)
    g=zarr.open_group(str(B.parent/'MitoVerse_data'/row['zarr']),mode='r')
    mask=np.load(O/(k+'.npy'),mmap_mode='r')
    a=next(x for x in lock['detail'] if x['model']==n and x['volume']==k)
    p=[np.load(R/'internal'/n/k/(c+'.npy'),mmap_mode='c' if c=='b' else 'r') for c in 'bcd']
    assert p[0].shape==mask.shape
    changed=0
    for sl,m in zip(p[0],mask):
        if m.any():
            changed+=int(np.count_nonzero(sl[m]>min(lock['thresholds'][0],lock['thresholds'][3])))
            sl[m]=0
    # Both seed and foreground boolean inputs unchanged => deterministic identity.
    if changed==0:x=a.copy()
    else:
        gt=g['mito'][:]
        ids,extra=reconstruct(p,lock['thresholds'],a['spacing'])
        s=VolumeScore()
        tp=fp=fn=0
        for y,z in zip(gt,ids):
            s.add(y,z,None)
            tp+=int(((y>0)&(z>0)).sum());fp+=int(((y==0)&(z>0)).sum());fn+=int(((y>0)&(z==0)).sum())
        x=collect(s,n,k)
        x.update(precision=tp/(tp+fp),recall=tp/(tp+fn),pixel_fp=fp,pixel_fn=fn)
    x.update(changed_voxels=changed,original_dice=a['Dice3D'],original_pq=a['PQ3D'],delta_dice=x['Dice3D']-a['Dice3D'],delta_pq=x['PQ3D']-a['PQ3D'])
    dump(dest,x)
    print(n,k,changed,x['Dice3D'],x['PQ3D'],flush=True)
    return x
if __name__=='__main__':
    O.mkdir(exist_ok=True)
    for k in val:
        path=O/(k+'.npy')
        if not path.exists():
            row=next(x for x in read(D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json') if x['volume_id']==k)
            g=zarr.open_group(str(B.parent/'MitoVerse_data'/row['zarr']),mode='r')
            a=g['img'][:]
            m=np.stack([mask2(x) for x in a])
            print(k,m.shape,m.sum(),flush=True)
            np.save(path,m)
            del a,m
    with concurrent.futures.ProcessPoolExecutor(3) as ex:
        rows=list(ex.map(evaluate,[(n,k) for k in val for n in models[::-1]]))
    ok=all(x['delta_dice']>=-1e-9 and x['delta_pq']>=-1e-9 for x in rows if x['volume']==val[0])
    with (O/'internal.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for x in rows for k in x)));w.writeheader();w.writerows(rows)
    dump(O/'gate.json',dict(passed=ok,lock_sha=hashlib.sha256((R/'bcd_internal_lock.json').read_bytes()).hexdigest(),normal=val[0],rule='per slice 4-connected exact zero, before both masks, no Dice or PQ loss on Jiang25 for any model'))
    print('GATE',ok)
