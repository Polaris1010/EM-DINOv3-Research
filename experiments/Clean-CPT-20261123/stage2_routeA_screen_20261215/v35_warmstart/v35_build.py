"""Generate the .97 paired runner from the audited A0.5 and F3 sources."""
from pathlib import Path
D=Path(__file__).resolve().parent
s=(D/'f3_smoke.py').read_text(encoding='utf8')
s=s.replace("D=Path(__file__).resolve().parent","WORK=Path(__file__).resolve().parent\nD=WORK.parent")
s=s.replace("assert arm in ('A1-F3','A2-F3'); use_context=True","assert arm in ('W0','W1'); use_context=True\nnative_run=arm=='W1'").replace('root=D/arm;root.mkdir()','root=WORK/arm;root.mkdir()').replace('wb.STEPS=8000','wb.STEPS=2000')
a=s.index("src=src.replace(hook,")
b=s.index("src=src.replace('boundary, contact)",a)
s=s[:a]+'''from v35_contact import contact as contact_target
src=src.replace(hook, \'\'\'    if not is_cem and native_run:
        _,_,native=contact_target(g,z,y,y+256,x,x+256)
        native=self.flip(native,fy,fx)
\'\'\'+hook)
'''+s[b:]
s=s.replace('ns=dict(vars(wb),use_z=use_context)','ns=dict(vars(wb),use_z=use_context,native_run=native_run,contact_target=contact_target)')
a=s.index('tns=dict(vars(wb))')
b=s.index('class Net',a)
s=s[:a]+'''import math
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
    train_source=train_source[:at]+\'\'\'            j=[i for i,x in enumerate(contact) if x[1] is not None]
            assert len(j)==2 and all(contact[i][1] is None for i in (0,2))
            native=torch.from_numpy(np.stack([contact[i][1] for i in j])).cuda()
            assert not (native & (~fg[j] | ~valid[j])).any()
            terms["boundary3d_weighted"]=sparse_loss(out[j,4],native,valid[j])
\'\'\'+train_source[at:]
    train_source=train_source.replace('            opt.step()',\'\'\'            if step%100==0 or step+1 in (200,500,1000,2000):
                norms=lambda ps:float(torch.stack([p.grad.detach().norm() for p in ps if p.grad is not None]).norm())
                print("GRADIENT",step+1,norms(net.extra["boundary3d"].parameters()),norms(net.head.decoder.parameters()),"positive",int(native.sum()),flush=True)
            opt.step()\'\'\')
exec(train_source,tns)
train=tns['train']
pred_src=inspect.getsource(e.predict).replace('net.kind == "z" and neighbors','neighbors')
if native_run:
    pred_src=pred_src.replace('4 if net.kind == "boundary"','5 if net.kind == "boundary"').replace('maps[:, 3].sigmoid_()','maps[:, 3:].sigmoid_()')
ns=dict(vars(e));exec(pred_src,ns)
predict=ns['predict']
'''+s[b:]
s=s.replace("    if arm=='A2-F3':self.head.decoder.raw=nn.Identity()\n    self.extra['boundary3d']=nn.Conv2d(32,1,1).cuda()\n","")
s=s.replace("    if use_context:\n", "    if use_context:\n",1)
s=s.replace(" def forward(self,x,context,affinity=False):","    if native_run:self.extra['boundary3d']=nn.Conv2d(32,1,1).cuda()\n def forward(self,x,context,affinity=False):")
s=s.replace("raw=dec.raw(x) if arm=='A1-F3' else x.new_zeros((len(x),32,*x.shape[-2:]))","raw=dec.raw(x)")
s=s.replace("    return torch.cat((self.head.fg(z),self.head.flow(z),self.extra['boundary'](z),self.extra['boundary3d'](z)),1),None","    out=[self.head.fg(z),self.head.flow(z),self.extra['boundary'](z)]\n    if native_run:out.append(self.extra['boundary3d'](z))\n    return torch.cat(out,1),None")
original=(D/'screen.py').read_text(encoding='utf8')
v=original[original.index('@torch.no_grad()\ndef validate'):original.index("for tag,budget in")]
# Persist only the probability volumes needed by the diagnostics.
v=v.replace('    def plane(z):','    def plane(z):').replace('    a=b=plane(0);c=plane(1)',"""    if native_run and tag=='final':
        maps_path=root/(k+'_prob.npy')
        maps=np.lib.format.open_memmap(maps_path,mode='w+',dtype='float32',shape=(2,*v.shape))
    else:maps=None
    a=b=plane(0);c=plane(1)""").replace('        ids[z]=lab','        ids[z]=lab\n        if maps is not None:maps[:,z]=b[[0,4]]')
v=v.replace("assert q['pred_instances']>0","assert q['pred_instances']>0\n    if maps is not None:\n        maps.flush();native_volume(v,maps,root,wb.me.source(rows[k]))\n    return q")
s=s[:s.index("write('protocol_stage2.json'")]+v+'''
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
(ROOT_READY:=WORK/(arm+'_STEP0.READY')).touch(exist_ok=False)
# Do not train W1 until the paired W0 has reproduced its archived score.
if native_run:
    import ctypes
    libc=ctypes.CDLL(None);fd=libc.inotify_init()
    assert fd>=0 and libc.inotify_add_watch(fd,os.fsencode(WORK),256|128)>=0
    while not (WORK/'W0_STEP0.READY').exists():os.read(fd,65536)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
train(root/'train',net,draws,cfg,helper,0)
for k in spl['val']:validate(net,k,'final')
print('DONE',flush=True)
'''
compile(s,'v35_warm.py','exec')
(D/'v35_warm.py').write_text(s,encoding='utf8')

