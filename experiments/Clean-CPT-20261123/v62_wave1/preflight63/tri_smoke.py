"""Internal volume diagnostic. No GT is opened until adaptation and scoring inputs are frozen."""
import torch,sys,csv,json,time,hashlib
from pathlib import Path
import numpy as np,zarr
import torch.nn.functional as F
D=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(D))
B=D.parents[2]
W=B/'clean_cpt_20261123/eval_wave1_seed20261014'
sys.path.insert(0,str(W))
import wave_train_v1 as wave
name=sys.argv[2]
out=D/"preflight63"/sys.argv[1]
out.mkdir()
wave.ROOT=out
torch.cuda.set_per_process_memory_fraction(.4)
_,build,_,cfg=wave.configure(name,'cellpose')
net,_=build('cellpose')
split=json.loads((D.parent/'stage2_routeA_screen_20261215/splits_final.json').read_text())[0]
paths={x['volume_id']:x['zarr'] for x in json.loads((D.parent/'routeA_3dflow_20261215/01_SPACING_MANIFEST.json').read_text()) if x['volume_id'] in split['train']+split['val']}

keys=['openorganelle_jrc_mus-kidney_recon-1_test0','han24_pos2','jiang25_vol2','muller21_high_c1','kunduri22_train02']
assert all(k in paths for k in keys)

import copy,ast
from planes import Plane
enc=net.enc
rows={x['volume']:x for x in csv.DictReader((D/'split_audit.csv').open())}
def planes(key):
    assert key in split['train']
    g=zarr.open_group(str(B.parent/'MitoVerse_data'/paths[key]),mode='r')
    spacing=ast.literal_eval(rows[key]['zyx_nm'])
    assert list(g.attrs.asdict()['mitoverse']['voxel_nm'])[::-1]==spacing
    z,y,x=np.array(g['img'].shape)//2
    assert min(z,y,x)>=72
    images=[];xyz=[]
    for i,name in enumerate(['XY','XZ','YZ']):
        start=[z-72,y-72,x-72]
        start[i]+=71.5
        plane=Plane(name,spacing,start,(144,144),(144,144))
        xyz.append(plane.world(np.stack(np.meshgrid(*[np.arange(9)*16+7.5]*2,indexing='ij'),-1)))
        sl=[slice(a-72,a+72) for a in [z,y,x]]
        sl[i]=slice([z,y,x][i]-1,[z,y,x][i]+1)
        images.append(g['img'][tuple(sl)].mean(i))
    for a,b in [(xyz[0][4,:],xyz[1][4,:]),(xyz[0][:,4],xyz[2][4,:]),(xyz[1][:,4],xyz[2][:,4])]:
        np.testing.assert_allclose(a,b)
    return (torch.tensor(np.stack(images),device='cuda').float()[:,None]/63.75-2).repeat(1,3,1,1),spacing
with (out/'tri.csv').open('x',newline='') as f:
 w=csv.writer(f);w.writerow('variant step volume z_weight loss grad_norm ema_delta'.split())
 for arm in ('equal','anisotropic'):
    student=copy.deepcopy(enc).eval().requires_grad_(True)
    teacher=copy.deepcopy(enc).eval().requires_grad_(False)
    opt=torch.optim.SGD(student.parameters(),lr=1e-5)
    def maps(m,x):return m.get_intermediate_layers(x,n=1)[0].reshape(3,9,9,1024)
    for step in range(6):
        key=keys[step%2]
        im,s=planes(key)
        with torch.no_grad():t=maps(teacher,im)
        p=maps(student,im)
        def lines(q):return [(q[0,4],q[1,4]),(q[0,:,4],q[2,4]),(q[1,:,4],q[2,:,4])]
        def loss(a,b):return 1-F.cosine_similarity(a,b).mean()
        z=min(1.,s[1]/s[0]) if arm=='anisotropic' else 1.
        terms=[]
        for i,((a,b),(u,v)) in enumerate(zip(lines(p),lines(t))):
            terms.extend([loss(a,v)*z,loss(b,u)*(z if i==2 else 1.)])
        obj=sum(terms)/(4*z+2)
        opt.zero_grad();obj.backward()
        grad=torch.nn.utils.clip_grad_norm_(student.parameters(),3,error_if_nonfinite=True)
        assert grad>0 and all(q.grad is None for q in teacher.parameters())
        opt.step()
        with torch.no_grad():
            ref=teacher.patch_embed.proj.weight.clone()
            for q,r in zip(teacher.parameters(),student.parameters()):q.lerp_(r,.1)
            delta=(ref-teacher.patch_embed.proj.weight).norm().item()
            assert delta>0
        w.writerow([arm,step,key,z,obj.item(),grad.item(),delta]);f.flush()
    del opt,teacher,student
(out/'DONE').touch()
