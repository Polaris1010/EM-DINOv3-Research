import os,sys,csv,json
from pathlib import Path
D=Path(__file__).resolve().parent
if __name__=='__main__':
 import numpy as np,cv2,numba,torch
 from PIL import Image
 from scipy import ndimage as nd
 sys.path.insert(0,str(D.parent/'r2_survival_20261203/final_3d_unification'))
 import final3d
 from frontier_models import MitoNet3D
 from topology import VolumeScore
 def offline(event,args):
    if event=='socket.connect' and isinstance(args[1],tuple) and args[1][0] not in ('127.0.0.1','::1'):raise RuntimeError('offline')
 sys.addaudithook(offline)
 torch.cuda.set_per_process_memory_fraction(4*2**30/torch.cuda.get_device_properties(0).total_memory)
 keys={r['volume_id'] for r in json.loads((D/'01_SPACING_MANIFEST.json').read_text()) if r['split']=='test' and any(x in r['volume_id'] for x in ('muller21','jurkat','mus-kidney','jiang25_vol0'))}
 assert len(keys)==6
 with torch.no_grad():
    model=MitoNet3D()
    for k in sorted(keys):
        print('START',k,flush=True)
        it=final3d.volumes({k});v=next(it)
        raw=np.asarray(v.raw[:])
        assert raw.dtype==np.uint8
        h=np.zeros(256,'i8')
        for a in raw:h+=np.bincount(a.ravel(),minlength=256)
        u=np.arange(256);p=h/h.sum();avg=u@p;sd=np.sqrt((u-avg)**2@p)
        info=dict(volume=k,shape=list(raw.shape),dtype=str(raw.dtype),minimum=int(np.flatnonzero(h)[0]),maximum=int(np.flatnonzero(h)[-1]),mean=avg,std=sd,zero=p[0],normalized_mean=(avg/255-.57571)/.12765,normalized_std=sd/(255*.12765))
        for q in [1,5,50,95,99]:info['p'+str(q)]=np.searchsorted(h.cumsum(),q/100*h.sum())
        z=len(raw)//2;gt=v.gt(z)[0]>0
        out=D/'axis_panels_v2'/k;out.mkdir(parents=True)
        def save(tag,im):Image.fromarray(im).save(out/(tag+'.png'))
        save('raw',raw[z]);edge=gt^nd.binary_erosion(gt)
        rgb=np.repeat(raw[z,:,:,None],3,axis=2);rgb[edge]=(255,210,0);save('GT',rgb)
        for mode in (['native','manual'] if 'jurkat' in k or 'muller' in k else ['native']):
            x=raw if mode=='native' else 255-raw
            axes={};planes={}
            def score(tag,vol):
                assert vol.shape==raw.shape
                meter=VolumeScore()
                for j in v.score_indices:
                    g,m=v.gt(j);meter.add(g,vol[j],m)
                mask=vol[z]>0;save(mode+tag,mask.astype('uint8')*255)
                overlay=rgb.copy();overlay[mask,1]=255;overlay[edge]=(255,210,0)
                save(mode+tag+'_overlay',overlay)
                r=dict(**info,mode=mode,view=tag,**meter.result())
                with open('01_AXES.csv','a',newline='') as f:
                    w=csv.DictWriter(f,r)
                    if not f.tell():w.writeheader()
                    w.writerow(r)
            for axis in model.engine.axes:
                tracks=model.engine.infer_on_axis(x,axis)[1];axes[axis]=tracks
                vol=np.zeros(x.shape,'uint32')
                model.legacy.fill_volume(vol,tracks[0].instances)
                tag=str(axis).upper();assert tag in ('XY','XZ','YZ'),axis
                score(tag,vol)
                if 'jiang' in k:planes[tag]=vol>0
                del vol
            vol=next(model.consensus(axes,None,model.config))[0]
            score('consensus',vol);del vol
            if planes:
                # Through-plane weight is xy/z. Only semantic quantities for this reference.
                mask=(planes['XY'].astype(float)+.375*(planes['XZ'].astype(float)+planes['YZ']))>.875
                assert np.array_equal(mask,planes['XY'])
                print('Anisotropy weighted binary vote reduces exactly to XY',flush=True)
        print('DONE',k,flush=True)
        it.close();v.close()

