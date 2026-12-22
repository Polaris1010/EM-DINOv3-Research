from real_fusion import *
import tifffile,csv,zarr
from scipy import ndimage as ndi
from skimage.measure import label
from skimage.segmentation import watershed
from collections import Counter
import itertools
sys.path.insert(0,str(W))
sys.path.insert(0,str(D.parent/'routeA_3dflow_20261215'))
from oracle import VolumeScore
import wave_train_v1 as wave
root=Path('rescue20')
out=root/'mve_three_tracks'
wave.ROOT=out/'tta'
trainer,build,_,cfg=wave.configure('Clean-C0_100k','cellpose')
import heads_decode as hd
from evaluate_new import stats
net,_=build('cellpose')
src=W/'runs/Clean-C0_100k/cellpose'
assert trainer.sha(src/'best.pt')==wave.read(src/'trained.json')['weights_sha256']
net.head.load_state_dict(torch.load(src/'best.pt',map_location='cpu',weights_only=True))
net.eval().requires_grad_(False)
lock=wave.read(src/'locked.json')
cm=wave.read(B/'cem_mitolab_three_20261118/manifest.json')
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.8)
def cem(g,n):
    a=B.parent/'MitoNet/dataset/EMPIAR-11037/cem_mitolab'/g
    return tuple(tifffile.imread(a/k/n) for k in ('images','masks'))
@torch.no_grad()
def vector(a,wt):
    # Fixed-grid, foreground weighted patch pooling. No test labels.
    t=torch.as_tensor(np.ascontiguousarray(a),device='cuda').float()[None,None]
    t=F.interpolate(t,(256,256),mode='bilinear',align_corners=False)
    p=torch.as_tensor(np.ascontiguousarray(wt),device='cuda').float()[None,None]
    w=F.interpolate(p,(16,16),mode='area').flatten()
    if w.sum()==0:return None
    with torch.autocast('cuda',dtype=torch.bfloat16):
        f=net.enc.get_intermediate_layers(((t/255-.5)/.25).repeat(1,3,1,1),n=[23])[0][0].float()
    return F.normalize((f*w[:,None]).sum(0),dim=0)
def prototype():
    vs=[]
    for g in sorted(set(cm['groups'])-set(cm['validation'])):
        n=sorted(cm['groups'][g])[0][0]
        a,y=cem(g,n)
        v=vector(a,y>0)
        if v is not None:vs.append(v)
    p=F.normalize(torch.stack(vs).mean(0),dim=0)
    print('train-only prototype',len(vs),flush=True);np.save(out/'p_mito.npy',p.cpu().numpy())
    return p
p=prototype()
def signals(a,q):
    q=np.clip(q,1.e-6,1-1.e-6)
    v=vector(a,q>.5)
    return float(np.mean(q*np.log(q)+(1-q)*np.log(1-q))),float(v@p) if v is not None else -2.
def write(kind,k,rows):
    for r in rows:
        r.update(model=kind,key=k)
    f=out/'TRACK1_TTA_PS.csv'
    with f.open('a') as h:
        w=csv.DictWriter(h,fieldnames=rows[0])
        if h.tell()==0:w.writeheader()
        w.writerows(rows)
    print(kind,k,rows[0],flush=True)
def report():
    rr=list(csv.DictReader((out/'TRACK1_TTA_PS.csv').open()))
    with (out/'TRACK1_TTA_PS.md').open('w') as f:
        print('# Unsupervised routing\nCEM validation 175 views. Jiang and Müller are development volumes. Müller has reversed acquisition polarity. Inverted correction uses the two swapped candidates. No labels in routing. CEM has no 3D context.\n',file=f)
        print('|model|source|rule|n|flip %|synthetic recovery %|Dice|PQ|\n|---|---|---|---|---|---|---|---|',file=f)
        for m,k in sorted(set((x['model'],x['key'].split('/')[0]) for x in rr)):
            for field in ['entropy','cos']:
                for mode in ['default','polarity','scale']:
                    sel=[]
                    for z in sorted(set(x['key'] for x in rr if x['model']==m and x['key'].split('/')[0]==k)):
                        cand=[x for x in rr if x['key']==z and x['model']==m and ((float(x['scale'])==1 or mode=='scale') and (int(x['inv'])==0 or mode=='polarity'))]
                        if cand:sel.append(max(cand,key=lambda x:float(x[field])))
                    if not sel:continue
                    avg=lambda a:np.mean([float(x[a]) for x in sel])
                    rate=100*avg('inv')
                    print(f"|{m}|{k}|{field} {mode}|{len(sel)}|{rate:.2f}|{100-rate if mode=='polarity' and k!='muller21_high_c1' else 'NA'}|{avg('dice'):.5f}|{avg('pq'):.5f}|",file=f)
opts=[(1,0),(1,1),(.75,0),(1.25,0)]
@torch.inference_mode()
def plane(a,gt):
    res=[]
    for scale,inv in opts:
        image=ndi.zoom(a,scale,order=1) if scale!=1 else a
        if inv:image=255-image
        maps=hd.predict(net,image,'cellpose')
        e,c=signals(image,maps[0])
        ids=next(hd.decoded_grid('cellpose',maps,[tuple(lock['params'])]))[1]
        fac=np.array(gt.shape)/np.array(ids.shape)
        ids=ndi.zoom(ids,fac,order=0)
        mask=ndi.zoom(maps[0],fac,order=1)>.5
        d=2*np.sum(mask&(gt>0))/max(1,mask.sum()+(gt>0).sum())
        res.append(dict(scale=scale,inv=inv,entropy=e,cos=c,dice=d,pq=stats(gt,ids)['PQ']))
    return res
assert len(lock['examples'])==175
for g,n in lock['examples']:
    assert g in cm['validation']
    write('HeadD','cem/'+n,plane(*cem(g,n)))
report()
from cal27 import truth
for key in ['jiang25_vol2','muller21_high_c1']:
    y,_=truth(key);a=y # same group
    from cal27 import paths
    a=zarr.open_group(str(B.parent/'MitoVerse_data'/next(x['zarr'] for x in paths if x['volume_id']==key)),mode='r')['img']
    rows=[plane(a[z],y[z]) for z in range(a.shape[0])]
    write('HeadD',key,[{j:np.mean([x[j] for x in candidates]) if j not in ('inv','scale') else candidates[0][j] for j in candidates[0]} for candidates in zip(*rows)])
    report()
exec(Path('tta3_27.py').read_text())
