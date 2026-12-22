import sys,numpy as np
from scipy import ndimage as nd
from affogato.segmentation import compute_mws_segmentation
off=[(-1,0,0),(0,-1,0),(0,0,-1),(-2,0,0),(0,-3,0),(0,0,-3),(0,-9,0),(0,0,-9),(0,-3,-3)]
a=np.load(sys.argv[1],mmap_mode='r')
fg=a[0]>.5
assert len(a)==10
# Independent components have no attractive cross-component path. No splitting within a component.
cc,n=nd.label(fg)
res=np.zeros(fg.shape,np.uint32);base=0
for i,sl in enumerate(nd.find_objects(cc),1):
    mask=cc[sl]==i
    if mask.sum()<2:
        base+=1;res[sl][mask]=base;continue
    pad=[(0,max(0,10-d)) for d in mask.shape]
    v=compute_mws_segmentation(np.pad(a[(slice(1,None),*sl)],[(0,0)]+pad),off,3,mask=np.pad(mask,pad))
    lab=v[tuple(slice(0,d) for d in mask.shape)][mask]
    res[sl][mask]=base+lab;base+=int(lab.max())
np.save(sys.argv[2],res)
print('affogato MWS',n,base)
