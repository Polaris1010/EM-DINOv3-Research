"""Six-neighbor label targets. A missing neighbor never supplies a negative edge."""
import numpy as np

def contact(volume,z,y0,y1,x0,x1):
    depth,height,width=volume['mito'].shape
    yl,xl=max(0,y0-1),max(0,x0-1)
    yh,xh=min(height,y1+1),min(width,x1+1)
    sl=np.s_[max(0,z-1):min(depth,z+2),yl:yh,xl:xh]
    gt=np.asarray(volume['mito'][sl])
    valid=np.asarray(volume['mask'][sl])!=0 if 'mask' in volume else np.ones(gt.shape,bool)
    edge=np.zeros(gt.shape,bool)
    for ax in range(3):
        a=[slice(None)]*3;b=a.copy()
        a[ax]=slice(None,-1);b[ax]=slice(1,None)
        a,b=tuple(a),tuple(b)
        cross=(gt[a]>0)&(gt[b]>0)&valid[a]&valid[b]&(gt[a]!=gt[b])
        edge[a]|=cross;edge[b]|=cross
    center=(z-max(0,z-1),slice(y0-yl,y1-yl),slice(x0-xl,x1-xl))
    return gt[center],valid[center],edge[center]

def window_location(groups,index,seed):
    rng=np.random.default_rng(np.random.SeedSequence([seed,index,1]))
    gidx=int(rng.integers(len(groups)))
    group=groups[gidx]
    depth,h,w=group['img'].shape
    for _ in range(512):
        z,y,x=map(int,(rng.integers(depth),rng.integers(h-255),rng.integers(w-255)))
        sl=np.s_[z,y:y+256,x:x+256]
        if 'mask' not in group or np.any(group['mask'][sl]):return gidx,z,y,x
    raise RuntimeError(f'No valid crop for draw {index}')
