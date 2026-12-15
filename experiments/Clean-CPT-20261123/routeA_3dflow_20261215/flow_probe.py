"""Development-only geometry probe. No gradients, no model selection on test data."""
import json,sys,csv,time
from pathlib import Path
import numpy as np
from scipy import ndimage as nd,sparse
from skimage.segmentation import watershed
from skimage.morphology import h_maxima
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'r2_survival_20261203/diag_3d_20261214'))
from oracle import VolumeScore,metrics
def field(mask,s):
    s=np.array(s,float)
    idx=np.argwhere(mask)
    out=np.zeros((len(s),*mask.shape),np.float32)
    if not len(idx):return out
    loc=tuple(idx.T)
    root=np.argmin(np.sum(((idx-np.median(idx,0))*s)**2,axis=1))
    lut=np.full(mask.shape,-1,int);lut[loc]=np.arange(len(idx))
    ker=nd.generate_binary_structure(len(s),1).astype(float)
    for a in range(len(s)):
        for i in [-1,1]:
            u=np.zeros(len(s),int);u[a]=i;ker[tuple(u+1)]=(s.min()/s[a])**2
    ker/=ker.sum()
    T=np.zeros(mask.shape)
    for _ in range(2*sum(mask.shape)):
        T[tuple(idx[root])]+=1
        T=nd.convolve(T,ker,mode='constant')*mask
    g=np.array(np.gradient(np.log1p(T),*s))*mask
    return g/np.maximum(np.linalg.norm(g,axis=0),1e-35)
def fields(y,s):
    f=np.zeros((y.ndim,*y.shape),np.float32)
    for i,sl in enumerate(nd.find_objects(y),1):
        if not sl:continue
        m=np.pad(y[sl]==i,1)
        f[(slice(None),*sl)]+=field(m,s)[(slice(None),)+(slice(1,-1),)*y.ndim]
    return f
def advect(f,m,s):
    pos=np.array(np.where(m),float);allpos=pos.copy()
    for _ in range(2*sum(m.shape)):
        v=np.stack([nd.map_coordinates(t,pos,order=1,mode='nearest') for t in f])
        q=pos+.65*min(s)*v/np.array(s)[:,None]
        ok=nd.map_coordinates(m.astype('u1'),q,order=0)>0
        q[:,~ok]=pos[:,~ok]
        if np.max(abs(q-pos),initial=0)<.001:break
        pos=q
    sink=tuple(np.rint(pos).astype(int))
    h=np.zeros_like(m);h[sink]=1
    ids=nd.label(h,np.ones((3,3,3)))[0]
    out=np.zeros(m.shape,'i');out[tuple(allpos.astype(int))]=ids[sink]
    return out
def affinity(y):
    m=y>0;idx=np.zeros_like(y,int);idx[m]=np.arange(m.sum())
    pairs=[]
    for i in range(3):
        a,b=[tuple(slice(j,-1 if not j else None) if k==i else slice(None) for k in range(3)) for j in (0,1)]
        ok=m[a]&(y[a]==y[b])
        pairs.append((idx[a][ok],idx[b][ok]))
    x,z=map(np.concatenate,zip(*pairs))
    graph=sparse.coo_matrix((np.ones(x.size),(x,z)),shape=(m.sum(),)*2)
    out=np.zeros_like(y);out[m]=sparse.csgraph.connected_components(graph,directed=False)[1]+1
    return out
def measure(y,p):
    v=VolumeScore()
    for a,b in zip(y,p):v.add(a,b,None)
    q=metrics(v)
    return {k:q[k] for k in ('PQ3D','Dice3D','AP50_3D','AP75_3D','VI_split','VI_merge','MAE3D')}
def record(file,row):
    with (D/file).open('a',newline='') as f:
        w=csv.DictWriter(f,row)
        if f.tell()==0:w.writeheader()
        w.writerow(row)
def probe(k,y,s,train=False):
    t=time.time();m=y>0
    f=fields(y,s)
    dist=nd.distance_transform_edt(m,sampling=s)
    b=m&(nd.maximum_filter(y,footprint=nd.generate_binary_structure(3,1))!=nd.minimum_filter(y,footprint=nd.generate_binary_structure(3,1)))
    core=m&~b
    d=np.zeros_like(dist)
    for i in np.unique(y)[1:]:d+=nd.distance_transform_edt(y==i,sampling=s)
    rng=np.random.default_rng(20261015)
    variants={'F0':advect(f,m,s),'F3':watershed(b.astype(float),nd.label(core)[0],mask=m),
              'F1_EDT_basins':watershed(-d,nd.label(h_maxima(d,min(s))&m)[0],mask=m),'F2':affinity(y)}
    for case in ('noise','missing','boundary'):
        g=f.copy()
        if case=='noise':
            g+=.05*rng.normal(size=g.shape)*m
            g/=np.maximum(np.linalg.norm(g,axis=0),1e-10)
        if case=='missing':g[:,rng.random(y.shape)<.05]=0
        if case=='boundary':g[:,b&(rng.random(y.shape)<.05)]=0
        variants['F0_'+case]=advect(g,m,s)
    scores={}
    for a,p in variants.items():
        q=measure(y,p);scores[a]=round(q['PQ3D'],4)
        record('03_GT_FLOW_ROBUSTNESS.csv' if a.startswith('F0_') else '03_GT_FLOW_ORACLE.csv',dict(volume=k,method=a,instances=int(y.max()),**q))
    if train:
        g=np.stack([fields(nd.label(l>0)[0],s[1:]) if l.max()==1 else fields(l,s[1:]) for l in y],axis=1)
        r=np.linalg.norm(f[1:],axis=0);u=np.linalg.norm(g,axis=0)
        c=np.clip((g*f[1:]).sum(0)/np.maximum(r*u,1e-9),-1,1)
        for i in range(1,y.max()+1):
            mask=y==i;v=mask&(r>1e-5)&(u>1e-5);a=c[v]
            if not len(a):continue
            record('04_2D_3D_FLOW_CONFLICT.csv',dict(volume=k,instance=i,voxels=int(mask.sum()),n=len(a),ratio=s[0]/s[1],near_zero=(r[mask]<=1e-5).mean(),cos=a.mean(),amp_diff=abs(r[v]-u[v]).mean(),**{'p'+str(j):np.percentile(a,j) for j in (10,25,50,75,90)},**{'gt'+str(j):(a<(0 if j==90 else np.cos(np.deg2rad(j)))).mean() for j in (30,60,90)}))
    print(k,scores,round(time.time()-t,2),flush=True)
def synthetic():
    z,y,x=np.indices((31,31,31))-15
    p=x*x+y*y
    for k,m in dict(sphere=p+z*z<64,rod=((x-z)**2+y*y<12)&(abs(x)<11)&(abs(z)<11),
        ring=(np.sqrt(p)-9)**2+z*z<10,U=((np.sqrt(p)-9)**2+z*z<10)&(y<5),
        Y=(z*z+(abs(x)-np.maximum(y,0))**2<9)&(abs(y)<10),
        contact=(p+z*z<100)*(1+(x>=0).astype(int))).items():
        probe(k,m.astype('i'),[1,1,1])
def real():
    import zarr
    for a in sorted(json.loads((D/'01_SPACING_MANIFEST.json').read_text()),key=lambda a:a['split']!='val'):
        if a['split'] not in ('train','val'):continue
        k=a['volume_id'];s=a['spacing_zyx_nm']
        vol=zarr.open_group(str(D.parents[3]/'MitoVerse_data'/a['zarr']),mode='r')
        y=vol['mito'][:]
        assert y.ndim==3 and list(y.shape)==a['native_shape']
        if 'mask' in vol:y[vol['mask'][:]==0]=0
        _,ids=np.unique(y,return_inverse=True);del y
        ids=ids.reshape(a['native_shape']).astype('i')
        sl=nd.find_objects(ids)
        selected=0
        for i,box in enumerate(sl,1):
            if not box or any(b.start==0 or b.stop==n for b,n in zip(box,ids.shape)):continue
            if np.prod([b.stop-b.start for b in box])>130000:continue
            m=ids[box]==i
            if m.sum()<500 or nd.label(m)[1]!=1:continue
            probe(k+'#'+str(i),np.pad(m.astype('i'),2),s,a['split']=='train')
            selected+=1
            if selected>=4:break
        print('SAMPLE',k,selected,flush=True)
        del ids
if __name__=='__main__':
    synthetic()
    if '--real' in sys.argv:real()
