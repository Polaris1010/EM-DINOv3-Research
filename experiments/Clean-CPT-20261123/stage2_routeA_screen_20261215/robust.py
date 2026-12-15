import numpy as np,csv,json,sys,time,os,zarr
from pathlib import Path
from scipy import ndimage as nd,sparse
from skimage.segmentation import watershed
D=Path.cwd();P=D.parent/'routeA_3dflow_20261215'
sys.path.insert(0,str(P))
from oracle import VolumeScore,metrics
def read(f):return list(csv.DictReader((P/f).open()))
def test(k,y,valid):
 print('START',k,flush=True)
 rng=np.random.default_rng(20261015);m=y>0
 mid=np.array(y.shape)//2
 for fg in ['clean','fp','fn','cut']:
    mask=m.copy()
    if fg=='fp':mask|=nd.binary_dilation(m)&(rng.random(m.shape)<.05)&valid
    if fg=='fn':mask&=rng.random(m.shape)>.05
    if fg=='cut':mask[:,:,mid[2]]=False
    n=int(mask.sum())
    if not n:continue
    ix=np.full(y.shape,-1);ix[mask]=np.arange(n);coords=np.argwhere(mask);g=y[mask]
    def edges(step):
        pairs=[]
        for axis in range(3):
            a,b=[tuple(slice(None,-step) if j==axis else slice(None) for j in range(3)),tuple(slice(step,None) if j==axis else slice(None) for j in range(3))]
            ok=mask[a]&mask[b];pairs.append(np.stack([ix[a][ok],ix[b][ok]]))
        return np.concatenate(pairs,axis=1)
    u,v=edges(1);x,z=edges(4)
    pos=(g[u]==g[v])&(g[u]>0);contact=(g[u]!=g[v])&(g[u]>0)&(g[v]>0)
    for case in ['ideal','drop1','drop5','drop10','false5','one','cluster','repel','block','z_gap']:
        t=time.time();r=rng.random(len(u));a=pos.copy()
        if case.startswith('drop'):a&=r>=int(case[4:])/100
        if case=='false5':a|=contact&(r<.05)
        if case in ('one','cluster') and contact.any():
            j=np.flatnonzero(contact)[0];a[j]=True
            if case=='cluster':a|=contact&(np.max(abs(coords[u]-coords[u[j]]),1)<=3)
        if case=='block':a&=np.max(abs(coords[u]-mid),1)>3
        if case=='z_gap':a&=~((coords[u,0]==mid[0])&(coords[v,0]!=mid[0]))
        rep=(g[x]!=g[z])
        if case=='repel':rep^=rng.random(len(x))<.05
        def cc(active):
            return sparse.csgraph.connected_components(sparse.coo_matrix((np.ones(active.sum()),(u[active],v[active])),shape=(n,n)),directed=False)[1]
        # Conservative partition: keep cycle-supported edges. Reconsider bridges with component-level veto.
        deg=np.bincount(np.r_[u[a],v[a]],minlength=n)
        strong=a&(deg[u]>=4)&(deg[v]>=4)
        c=cc(strong)
        def partition(long):
            s,t=c[u],c[v];q,w=s[~a],t[~a]
            if long:q,w=np.r_[q,c[x[rep]]],np.r_[w,c[z[rep]]]
            code=lambda l,h:np.minimum(l,h).astype('int64')*n+np.maximum(l,h)
            return cc(strong|(a&~np.isin(code(s,t),code(q,w))))
        boundary=np.zeros(n,bool);boundary[u[~a]]=True;boundary[v[~a]]=True
        b=np.zeros_like(mask);b[mask]=boundary
        for alg in ['F2a','F2b','F2c','F3']:
            if alg=='F3':p=watershed(b.astype(float),nd.label(mask&~b)[0],mask=mask)
            else:
                p=np.zeros(y.shape,'i');p[mask]=1+(cc(a) if alg=='F2a' else partition(alg=='F2c'))
            s=VolumeScore()
            for h,j in zip(y,p):s.add(h,j,None)
            q=metrics(s);l=len(s.gt);o=len(s.pred)
            tp=round(q['AP50_3D']*(l+o)/(1+q['AP50_3D']));rq=2*tp/(l+o)
            row=dict(key=k,fg=fg,case=case,method=alg,contact_edges=contact.sum(),false_edges=(contact&a).sum(),RQ=rq,SQ=q['PQ3D']/rq if rq else None,recovery=tp/l,nmae=abs(l-o)/l,**q)
            with open('F2_REPRESENTATION_ORACLE.csv' if case=='ideal' and fg=='clean' else 'F2_ROBUSTNESS.csv','a',newline='') as f:
                w=csv.DictWriter(f,row)
                if not f.tell():w.writeheader()
                w.writerow(row)
 print('DONE',k,flush=True)
from flow_probe import synthetic
synthetic.__globals__['probe']=lambda k,y,s:test(k,y,np.ones_like(y,bool))
synthetic()
for a in json.loads((P/'01_SPACING_MANIFEST.json').read_text()):
 if a['split'] not in ('train','val'):continue
 k=a['volume_id'];v=zarr.open_group(str(D.parents[3]/'MitoVerse_data'/a['zarr']),mode='r')
 y=v['mito'][:];valid=v['mask'][:]!=0 if 'mask' in v else np.ones(y.shape,bool);y[~valid]=0
 labs=np.unique(y);assert labs[0]==0
 keys=[([labs[int(r['volume'].split('#')[1])]],r['volume']) for r in read('03_GT_FLOW_ORACLE.csv') if r['method']=='F0' and r['volume'].startswith(k+'#')]
 keys+=[([int(r['id1']),int(r['id2'])],k+'_pair') for r in read('03_CONTACT_PAIRS.csv') if r['volume']==k and r['method']=='F0']
 for ids,name in keys:
    m=np.isin(y,ids);box=nd.find_objects(m.astype('u1'))[0]
    sl=tuple(slice(max(0,b.start-2),b.stop+2) for b in box)
    test(name,np.where(m[sl],y[sl],0),valid[sl]);del m
 best=0
 for center in np.linspace(0.2,.8,7):
    sl=tuple(slice(int(t*n)-h,int(t*n)+h) for t,n,h in zip([center,.5,.5],y.shape,[10,48,48]))
    count=len(np.unique(y[sl]))
    if count>best:best=count;crop=sl
 if best>=4:test(k+'_dense_truncated',y[crop],valid[crop])
 del y,valid
print('FINISHED')
