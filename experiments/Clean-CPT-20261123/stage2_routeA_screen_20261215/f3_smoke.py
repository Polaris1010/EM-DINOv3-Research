import sys,os,json,time,inspect,hashlib,resource
from pathlib import Path
import numpy as np, torch
from torch import nn
D=Path(__file__).resolve().parent
R=D.parent/'r2_survival_20261203'
U=R/'final_3d_unification'
sys.path[:0]=[str(U),str(R),str(D.parent/'routeA_3dflow_20261215')]
import final3d
from r2_common import wb,builder,read,WAVEB
from oracle import VolumeScore,metrics
from topology import Link
from context_core import encode
from heads_decode import decoded_grid
from run_context import smooth
import wave_b_eval as e
from volumes import open_me2
assert os.getenv('TMUX') and torch.cuda.device_count()==1
torch.cuda.set_per_process_memory_fraction(.55)
arm=sys.argv[1];assert arm in ('A1-F3','A2-F3'); use_context=True
root=D/arm;root.mkdir()
seed=20261015;wb.STEPS=8000
spl=read(D/'splits_final.json')[0]
tr,val,tests,ex=wb.me.splits()
rows={r['id']:r for r in tr+[val]}
assert len(spl['train'])==12 and set(spl['train']).isdisjoint(spl['val']) and len(rows)==14
wb.me.splits=lambda:([rows[k] for k in spl['train']],val,tests,ex)
trainer,build,cfg=builder(root,'Clean-C1_100k',seed)
assert cfg['encoder_sha256'].startswith('22c3104f954b15f1')
src=inspect.getsource(wb.Draws.draw).replace('elif self.kind == "z":','elif self.kind == "boundary" and use_z:').replace('max(0, z-1), min(depth-1, z+1)','max(0,z-2),max(0,z-1),min(depth-1,z+1),min(depth-1,z+2)')
import textwrap
src=textwrap.dedent(src)
src=src.replace('context = None','context = None; native = None')
src=src.replace('        elif self.kind == "z":','        elif self.kind == "z":') # explicit hook below uses the modified branch
hook='    if not is_cem or self.kind == "large":'
assert hook in src
src=src.replace(hook, '''    if not is_cem:
        center=np.asarray(g["mito"][region])
        native=np.zeros(center.shape,bool)
        for ax in (0,1):
            lo=[slice(None)]*2;hi=lo.copy();lo[ax]=slice(None,-1);hi[ax]=slice(1,None)
            a,b=tuple(lo),tuple(hi)
            edge=(center[a]>0)&(center[b]>0)&(center[a]!=center[b])&valid[a]&valid[b]
            native[a]|=edge;native[b]|=edge
        for off in (-1,1):
            if 0<=z+off<depth:
                plane=np.s_[z+off,y:y+256,x:x+256]
                neighbor=np.asarray(g["mito"][plane])
                other=np.asarray(g["mask"][plane])!=0 if "mask" in g else np.ones_like(valid)
                native|=(center>0)&(neighbor>0)&(center!=neighbor)&valid&other
        native=self.flip(native,fy,fx)
'''+hook)
src=src.replace('boundary, contact)','boundary, (contact,native))')
ns=dict(vars(wb),use_z=use_context)
exec(textwrap.dedent(src),ns)
draws=wb.Draws('boundary','joint',trainer);draws.draw=ns['draw'].__get__(draws)
assert draws.protocol['me2_train_ids']==spl['train']
tns=dict(vars(wb))
train_source=inspect.getsource(wb.train).replace('4 if net.kind == "boundary"','5 if net.kind == "boundary"')
train_source=train_source.replace('np.stack(contact)','np.stack([x[0] for x in contact])')
anchor='            terms["flow"]'
at=train_source.index(anchor)
train_source=train_source[:at]+'''            j=[i for i,x in enumerate(contact) if x[1] is not None]
            assert j
            native=torch.from_numpy(np.stack([contact[i][1] for i in j])).cuda()
            terms["boundary3d"]=semantic(out[j,4],native.float(),valid[j])
'''+train_source[at:]
exec(train_source,tns)
train=tns['train']
ns=dict(vars(e));exec(inspect.getsource(e.predict).replace('net.kind == "z" and neighbors','neighbors').replace('4 if net.kind == "boundary"','5 if net.kind == "boundary"').replace('maps[:, 3].sigmoid_()','maps[:, 3:].sigmoid_()'),ns)
predict=ns['predict']
class Net(wb.System):
 def __init__(self,base):
    super().__init__(base,'boundary')
    self.removed_raw_parameters=sum(p.numel() for p in self.head.decoder.raw.parameters())
    if arm=='A2-F3':self.head.decoder.raw=nn.Identity()
    self.extra['boundary3d']=nn.Conv2d(32,1,1).cuda()
    print('trainable',sum(p.numel() for p in self.parameters() if p.requires_grad),'removed_raw',self.removed_raw_parameters,flush=True)
    if use_context:
        self.extra['ctx']=nn.ModuleList([nn.Sequential(nn.Conv3d(256,256,(1,3,3),padding=(0,1,1),groups=256),nn.GroupNorm(16,256),nn.GELU(),nn.Conv3d(256,256,(3,1,1),padding=(1,0,0),groups=256),nn.GroupNorm(16,256),nn.GELU(),nn.Conv3d(256,256,1)) for _ in range(2)]).cuda()
 def forward(self,x,context,affinity=False):
    
    dec=self.head.decoder
    idx=torch.tensor(list(context),device=x.device,dtype=torch.long)
    def project(v):
        return torch.stack([p(f.float()) for p,f in zip(dec.project,self.features(v))]).mean(0)
    loc=project(x)
    if context:
     nbr=project(torch.stack(list(context.values())).flatten(0,1)[:,None]).reshape(len(idx),4,256,16,16)
     t=torch.cat((nbr[:,:2],loc[idx,None],nbr[:,2:]),1).transpose(1,2)
     for layer in self.extra['ctx']:t=t+layer(t)
     loc=loc.index_copy(0,idx,t[:,:,2])
    z=dec.context(loc);raw=dec.raw(x) if arm=='A1-F3' else x.new_zeros((len(x),32,*x.shape[-2:]))
    for i,l in enumerate(dec.up):
        z=nn.functional.interpolate(z,scale_factor=2,mode='bilinear',align_corners=False)
        if i>=2:z=torch.cat((z,nn.functional.avg_pool2d(raw,2) if i==2 else raw),1)
        z=l(z)
    return torch.cat((self.head.fg(z),self.head.flow(z),self.extra['boundary'](z),self.extra['boundary3d'](z)),1),None
params=read(WAVEB/'runs/joint/Exp3A_HeadDB_BoundaryFlow/locked.json')['params'][:3]
lock=read(U/'pp3_lock.json')['base']
def write(name,data):(root/name).write_text(json.dumps(data,indent=2,default=str))
write('protocol_stage2.json',dict(arm=arm,commit='6311207',source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),seed=seed,encoder=cfg['encoder_sha256'],optimizer=cfg['optimizer'],lr=cfg['heads']['cellpose']['lr'],train=draws.protocol,val=spl['val'],pp3=lock,flow=params,smoke=200,reset=True,updates=8000,postprocess='native F3 6-neighbor contact targets; watershed fg=0.5 boundary=0.5; smoke only'))
@torch.no_grad()
def validate(net,k,tag):
    net.eval();v=open_me2(rows[k]);start=time.time();torch.cuda.reset_peak_memory_stats()
    from scipy.ndimage import label
    from skimage.segmentation import watershed
    fg=np.zeros(v.shape,bool);boundary=np.empty(v.shape,np.float32)
    for z in range(v.shape[0]):
        adj=[v.raw[np.clip(z+d,0,v.shape[0]-1)] for d in (-2,-1,1,2)]
        maps=predict(net,v.raw[z],adj)[0]
        assert maps.shape[0]==5 and np.isfinite(maps).all()
        fg[z]=maps[0]>.5;boundary[z]=maps[4]
        if z%20==0:print('inference',k,z,flush=True)
    markers,n=label(fg&(boundary<.5))
    print('foreground',int(fg.sum()),'markers',n,'boundary_quantiles',np.quantile(boundary[::4,::4,::4],[.01,.5,.99]),flush=True)
    ids=watershed(boundary,markers,mask=fg)
    s=VolumeScore()
    for z in v.score_indices:
        gt,mask=v.gt(z);s.add(gt,ids[z],mask)
    q=metrics(s);write(tag+k+'.json',dict(**q,seconds=time.time()-start,gib=torch.cuda.max_memory_reserved()/2**30,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cache_bytes=ids.nbytes))
    print(tag,k,q,flush=True);assert q['pred_instances']>0
for tag,budget in [('smoke',200)]:
 base,helper=build('cellpose');net=Net(base)
 assert not any(p.requires_grad for p in net.enc.parameters())
 if budget:
    from heads_targets import init_diffusion
    init_diffusion()
    class Repeat:
        protocol=draws.protocol
        samples=[draws.draw(i) for i in range(4)]
        def draw(self,i):return self.samples[i%4]
    test=Repeat()
    assert all((s[3] is not None)==(use_context and i%2==1) for i,s in enumerate(test.samples))
    train(root/tag,net,test,cfg,helper,200)
    assert all(p.grad is None for p in net.enc.parameters())
    validate(net,val['id'],tag)
 else:
    train(root/tag,net,draws,cfg,helper,0)
    for k in spl['val']:validate(net,k,tag)
 del net,base
print('DONE')


