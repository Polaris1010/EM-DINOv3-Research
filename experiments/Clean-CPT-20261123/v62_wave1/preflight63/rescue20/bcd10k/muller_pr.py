from decode import *
import sys
k='muller21_high_c1'
l=read(R/'bcd_internal_lock.json')
g=zarr.open_group(str(B.parent/'MitoVerse_data/data/muller21/high_c1.zarr'),mode='r')
gt=g['mito'][:]>0
black=g['img'][:]==0
border=np.zeros_like(gt)
for z,m in enumerate(black):
    bg=ndi.binary_fill_holes(~m)
    border[z]=~bg
print('gt,black,border',gt.sum(),black.sum(),border.sum())
for n in sys.argv[1:]:
    p=[np.load(R/'internal'/n/k/(c+'.npy'),mmap_mode='r') for c in 'bcd']
    ids,_=reconstruct(p,l['thresholds'],[16]*3)
    for tag,pr in [('final',ids>0),('pre',p[0]>l['thresholds'][3])]:
        tp=int((gt&pr).sum());fp=int(pr.sum())-tp;fn=int(gt.sum())-tp
        d=2*tp/(2*tp+fp+fn)
        if tag=='final':assert abs(d-next(x['Dice3D'] for x in l['detail'] if x['model']==n and x['volume']==k))<1e-7
        print(n,tag,'TP FP FN',tp,fp,fn,'P R Dice',round(tp/(tp+fp),6),round(tp/(tp+fn),6),round(d,6),'blackFP,borderFP',int((pr&~gt&black).sum()),int((pr&~gt&border).sum()),flush=True)
    del ids,p,pr
