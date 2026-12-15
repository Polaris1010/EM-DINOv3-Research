"""Second development pass. Keep whole contacting pairs and save directional panels."""
from flow_probe import *
import zarr
from PIL import Image,ImageDraw
from scipy.spatial import cKDTree
def render(a,key,gt,f,g,im,z,conf):
    im0=im[z]
    flat=lambda x:np.repeat(x[...,None],3,axis=2)
    def tile(x):return Image.fromarray(x.astype('uint8')).resize((360,360),Image.Resampling.NEAREST)
    out=Image.new('RGB',(1080,780),'white');d=ImageDraw.Draw(out)
    heat=np.zeros((*im0.shape,3));heat[:,:,0]=np.nan_to_num(conf)*255;heat[:,:,2]=np.nan_to_num(1-conf)*255
    heat[~np.isfinite(conf)]=60
    for i,(title,t) in enumerate([('EM',flat(im0)),('GT',flat(gt[z]*255)),('slice above / below',np.stack([gt[z-1],gt[z+1],gt[z+1]],-1)*255),('2D section',flat(im0)),('3D projected',flat(im0)),('angle 0 blue to 180 red',heat)]):
        x=i%3*360;y=i//3*390
        out.paste(tile(t),(x,y+30));d.text((x+3,y+5),title,fill='black')
        if i in (3,4):
            v=g if i==3 else f[1:,z]
            for r,c in np.argwhere(gt[z])[::max(1,int(gt[z].sum()/120))]:
                dx,dy=v[1,r,c],v[0,r,c]
                x0=x+(c+.5)*360/im0.shape[1];y0=y+30+(r+.5)*360/im0.shape[0]
                d.line([x0,y0,x0+10*dx,y0+10*dy],fill='yellow',width=2)
                d.ellipse((x0+10*dx-2,y0+10*dy-2,x0+10*dx+2,y0+10*dy+2),fill='red')
    out.save(a/(key+'.png'),dpi=(300,300))
def main():
    folder=D/'04_FLOW_CONFLICT_VISUALIZATIONS';folder.mkdir()
    (D/'03_GT_FLOW_VISUALIZATIONS').mkdir()
    for a in json.loads((D/'01_SPACING_MANIFEST.json').read_text()):
        if a['split'] not in ('train','val'):continue
        k=a['volume_id'];s=a['spacing_zyx_nm']
        print('START',k,flush=True)
        vol=zarr.open_group(str(D.parents[3]/'MitoVerse_data'/a['zarr']),mode='r')
        y=vol['mito'][:]
        if 'mask' in vol:y[vol['mask'][:]==0]=0
        labs,ids=np.unique(y,return_inverse=True);del y
        assert labs[0]==0
        ids=ids.reshape(a['native_shape']).astype('i')
        boxes=nd.find_objects(ids)
        candidates={}
        for i,b in enumerate(boxes,1):
            if not b or any(t.start==0 or t.stop==n for t,n in zip(b,ids.shape)):continue
            if np.prod([t.stop-t.start for t in b])>150000:continue
            m=ids[b]==i
            if m.sum()<500 or nd.label(m)[1]!=1:continue
            if 'mask' in vol and not np.all(vol['mask'][tuple(slice(t.start-1,t.stop+1) for t in b)]):continue
            candidates[i]=b
        visual=False;pair=False
        for i,b in candidates.items():
            if not visual and a['split']=='train':
                m=np.pad(ids[b]==i,2).astype('i')
                f=fields(m,s);z=m.sum((1,2)).argmax()
                g=fields(nd.label(m[z])[0],s[1:])
                den=np.linalg.norm(g,axis=0)*np.linalg.norm(f[1:,z],axis=0)
                ang=np.arccos(np.clip((g*f[1:,z]).sum(0)/np.where(den>1e-5,den,np.nan),-1,1))/np.pi
                render(folder,k+'_'+str(labs[i]),m,f,g,np.pad(vol['img'][b],2),z,ang);visual=True
            region=ids[tuple(slice(t.start-1,t.stop+1) for t in b)]
            for j in np.unique(region[nd.binary_dilation(region==i)]):
                if j<=i or j not in candidates:continue
                sl=tuple(slice(min(t.start,u.start),max(t.stop,u.stop)) for t,u in zip(b,candidates[j]))
                if np.prod([t.stop-t.start for t in sl])>180000:continue
                sub=ids[sl]
                y=np.pad((sub==i).astype('i')+2*(sub==j),2)
                m=y>0;f=fields(y,s)
                sep=nd.maximum_filter(y,footprint=nd.generate_binary_structure(3,1))!=nd.minimum_filter(y,footprint=nd.generate_binary_structure(3,1))
                preds={'F0':advect(f,m,s),'F2':affinity(y),'F3':watershed(sep.astype(float),nd.label(m&~sep)[0],mask=m)}
                masks=[y]
                for tag,p in preds.items():
                    record('03_CONTACT_PAIRS.csv',dict(volume=k,id1=labs[i],id2=labs[j],method=tag,**measure(y,p)))
                    masks.append(p)
                z=(nd.binary_dilation(y==1)&(y==2)).sum((1,2)).argmax()
                arr=np.concatenate([p[z] for p in masks],axis=1)
                Image.fromarray(np.uint8(np.stack([arr*73%255,arr*151%255,arr*43%255],-1))).resize((arr.shape[1]*5,arr.shape[0]*5),Image.Resampling.NEAREST).save(D/'03_GT_FLOW_VISUALIZATIONS'/(k+'.png'))
                pair=True;break
            if pair:break
        print('DONE',k,visual,pair,flush=True);del ids
if __name__=='__main__':main()
