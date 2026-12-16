import sys,os,json,time,inspect,hashlib,resource
from pathlib import Path
import numpy as np, torch
from torch import nn
WORK=Path(__file__).resolve().parent
D=WORK.parent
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
arm=sys.argv[1];assert arm in ('W0','W1'); use_context=True
native_run=arm=='W1'
root=WORK/(arm+'_contextfix');root.mkdir()
seed=20261015;wb.STEPS=2000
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
from v35_contact import contact as contact_target
src=src.replace(hook, '''    if not is_cem and native_run:
        _,_,native=contact_target(g,z,y,y+256,x,x+256)
        native=self.flip(native,fy,fx)
'''+hook)
src=src.replace('boundary, contact)','boundary, (contact,native))')
ns=dict(vars(wb),use_z=use_context,native_run=native_run,contact_target=contact_target)
exec(textwrap.dedent(src),ns)
draws=wb.Draws('boundary','joint',trainer);draws.draw=ns['draw'].__get__(draws)
assert draws.protocol['me2_train_ids']==spl['train']
import math
import torch.nn.functional as F
from train_heads import safe_save
from model import semantic,sha
from v35_evaluate import native_volume
tns=dict(vars(wb),root=root,safe_save=safe_save)
train_source=inspect.getsource(wb.train)
delimit=train_source.index('            for group in opt.param_groups:')
end=train_source.index('            opt.step()',delimit)
train_source=train_source[:delimit]+"""            for group in opt.param_groups:
                group['lr']=1e-5
"""+train_source[end:]
train_source=train_source.replace('if number % 2500 == 0 and not probe_steps and number < end:', 'if number in (200,500,1000,2000):')
train_source=train_source.replace('rng=torch.get_rng_state(),','rng=torch.get_rng_state(),').replace('cuda_rng=torch.cuda.get_rng_state()), ck)','cuda_rng=torch.cuda.get_rng_state()), run / f"step{number}.pt")')
train_source=train_source.replace('if number == 1 or number %','if number in (200,500,1000,2000) or number == 1 or number %')
train_source=train_source.replace('np.stack(contact)','np.stack([x[0] for x in contact])')
if native_run:
    weight_record=read(WORK/'WEIGHT_READY.json')
    pos_weight=torch.tensor(weight_record['pos_weight'],device='cuda')
    def sparse_loss(logits,truth,valid):
        z=logits[valid]; y=truth[valid].float()
        assert len(z)>0
        bce=F.binary_cross_entropy_with_logits(z,y,pos_weight=pos_weight)
        p=z.sigmoid()
        # No-positive windows still contribute valid negatives to BCE.
        dice=(1-(2*(p*y).sum()+1e-5)/(p.sum()+y.sum()+1e-5)) if y.any() else p.sum()*0
        return .25*(bce+dice)
    tns['sparse_loss']=sparse_loss
    train_source=train_source.replace('4 if net.kind == "boundary"','5 if net.kind == "boundary"')
    anchor='            terms["flow"]'
    at=train_source.index(anchor)
    train_source=train_source[:at]+'''            j=[i for i,x in enumerate(contact) if x[1] is not None]
            assert len(j)==2 and all(contact[i][1] is None for i in (0,2))
            native=torch.from_numpy(np.stack([contact[i][1] for i in j])).cuda()
            assert not (native & (~fg[j] | ~valid[j])).any()
            terms["boundary3d_weighted"]=sparse_loss(out[j,4],native,valid[j])
'''+train_source[at:]
    train_source=train_source.replace('            opt.step()','''            if step%100==0 or step+1 in (200,500,1000,2000):
                norms=lambda ps:float(torch.stack([p.grad.detach().norm() for p in ps if p.grad is not None]).norm())
                print("GRADIENT",step+1,norms(net.extra["boundary3d"].parameters()),norms(net.head.decoder.parameters()),"positive",int(native.sum()),flush=True)
            opt.step()''')
exec(train_source,tns)
train=tns['train']
pred_src=inspect.getsource(e.predict).replace('net.kind == "z" and neighbors','neighbors')
if native_run:
    pred_src=pred_src.replace('4 if net.kind == "boundary"','5 if net.kind == "boundary"').replace('maps[:, 3].sigmoid_()','maps[:, 3:].sigmoid_()')
ns=dict(vars(e));exec(pred_src,ns)
predict=ns['predict']
class Net(wb.System):
 def __init__(self,base):
    super().__init__(base,'boundary')
    self.removed_raw_parameters=sum(p.numel() for p in self.head.decoder.raw.parameters())
    print('trainable',sum(p.numel() for p in self.parameters() if p.requires_grad),'raw_skip_enabled',True,flush=True)
    if use_context:
        self.extra['ctx']=nn.ModuleList([nn.Sequential(nn.Conv3d(256,256,(1,3,3),padding=(0,1,1),groups=256),nn.GroupNorm(16,256),nn.GELU(),nn.Conv3d(256,256,(3,1,1),padding=(1,0,0),groups=256),nn.GroupNorm(16,256),nn.GELU(),nn.Conv3d(256,256,1)) for _ in range(2)]).cuda()
    if native_run:self.extra['boundary3d']=nn.Conv2d(32,1,1).cuda()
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
    z=dec.context(loc);raw=dec.raw(x)
    for i,l in enumerate(dec.up):
        z=nn.functional.interpolate(z,scale_factor=2,mode='bilinear',align_corners=False)
        if i>=2:z=torch.cat((z,nn.functional.avg_pool2d(raw,2) if i==2 else raw),1)
        z=l(z)
    out=[self.head.fg(z),self.head.flow(z),self.extra['boundary'](z)]
    if native_run:out.append(self.extra['boundary3d'](z))
    return torch.cat(out,1),None
params=read(WAVEB/'runs/joint/Exp3A_HeadDB_BoundaryFlow/locked.json')['params'][:3]
lock=read(U/'pp3_lock.json')['base']
def write(name,data):(root/name).write_text(json.dumps(data,indent=2,default=str))
@torch.no_grad()
def validate(net,k,tag):
    net.eval();v=open_me2(rows[k]);start=time.time();torch.cuda.reset_peak_memory_stats()
    link=Link(*lock);ids=np.lib.format.open_memmap(root/(tag+k+'.npy'),mode='w+',dtype='uint32',shape=v.shape)
    def plane(z):
        adj=[v.raw[np.clip(z+d,0,v.shape[0]-1)] for d in (-2,-1,1,2)] if use_context else None
        return predict(net,v.raw[z],adj)[0]
    if native_run and tag=='final':
        maps_path=root/(k+'_prob.npy')
        maps=np.lib.format.open_memmap(maps_path,mode='w+',dtype='float32',shape=(2,*v.shape))
    else:maps=None
    a=b=plane(0);c=plane(1)
    for z in range(v.shape[0]):
        sm=smooth((a,b,c),'middle_heavy','cellpose')
        _,lab=next(decoded_grid('cellpose',sm[:3],[params]))
        ids[z]=lab
        if maps is not None:maps[:,z]=b[[0,4]]
        link.add(z,lab,encode(net,v.raw[z]).float().cpu().numpy())
        a,b,c=b,c,plane(z+2) if z+2<v.shape[0] else c
    lut=link.finish();s=VolumeScore()
    for z in v.score_indices:
        gt,mask=v.gt(z);s.add(gt,lut[z][ids[z]],mask)
    q=metrics(s);write(tag+k+'.json',dict(**q,seconds=time.time()-start,gib=torch.cuda.max_memory_reserved()/2**30,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cache_bytes=ids.nbytes))
    print(tag,k,q,flush=True);assert q['pred_instances']>0
    if maps is not None:
        maps.flush();native_volume(v,maps,root,wb.me.source(rows[k]))
    return q

ck=D/'A05/screen/best.pt'
receipt=read(ck.parent/'trained.json')
digest=sha(ck)
assert receipt['step']==8000 and receipt['weights_sha256']==digest and receipt['frozen_weights_verified']
base,helper=build('cellpose')
net=Net(base)
assert not any(p.requires_grad for p in net.enc.parameters())
initial=torch.load(ck,map_location='cpu',weights_only=True)
assert set(initial)=={'head','extra','lora'} and not initial['lora']
for name in ('head','extra'):
    module=getattr(net,name);existing=module.state_dict()
    added=set(existing)-set(initial[name])
    assert added==({'boundary3d.weight','boundary3d.bias'} if native_run and name=='extra' else set())
    assert all(key in existing and v.shape==existing[key].shape for key,v in initial[name].items())
    module.load_state_dict(existing|initial[name],strict=True)
    assert all(torch.equal(v,module.state_dict()[key].cpu()) for key,v in initial[name].items())
draws.protocol.update(weight_sha256=digest,lr=1e-5,schedule='constant',optimizer_reset=True,
                      native_boundary_weight=0.5 if native_run else 0,seed=seed)
write('WARMSTART_PROTOCOL.json',dict(arm=arm,checkpoint_sha256=digest,encoder=cfg['encoder_sha256'],
       train=draws.protocol,val=spl['val'],pp3=lock,flow=params,seed=seed,lr=1e-5,updates=2000,
       native_weight=weight_record if native_run else None,boundary_threshold=.5,foreground_threshold=.5))
safe_save(net.state(),root/'step0.pt')
from heads_targets import init_diffusion
init_diffusion()
sample=draws.draw(1)
assert sample[3] is not None and ((sample[-1][1] is not None)==native_run)
if native_run:
    x=torch.from_numpy(sample[0]).cuda()[None,None]
    ctx={0:torch.from_numpy(sample[3]).cuda()}
    with torch.inference_mode():
        expanded=net(x,ctx)[0]
        native_run=False
        reference=net(x,ctx)[0]
        native_run=True
    assert expanded.shape[1]==5 and torch.equal(expanded[:,:4],reference)
    print('STEP0 shared output identity passed',flush=True)
else:
    for k in spl['val']:
        score=validate(net,k,'step0')
        old=read(D/'A05'/('screen'+k+'.json'))
        for metric in ('PQ3D','Dice3D'):
            assert abs(score[metric]-old[metric])<1e-6,(k,metric,score[metric],old[metric])
print('STEP0 passed',flush=True)
(ROOT_READY:=WORK/(arm+'_CTX_STEP0.READY')).touch(exist_ok=False)
# Do not train W1 until the paired W0 has reproduced its archived score.
if native_run:
    import ctypes
    libc=ctypes.CDLL(None);fd=libc.inotify_init()
    assert fd>=0 and libc.inotify_add_watch(fd,os.fsencode(WORK),256|128)>=0
    while not (WORK/'W0_CTX_STEP0.READY').exists():os.read(fd,65536)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
train(root/'train',net,draws,cfg,helper,0)
for k in spl['val']:validate(net,k,'final')
print('DONE',flush=True)

