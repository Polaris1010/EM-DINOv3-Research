from grl import Reverse
"""Engineering prototype only. Classify synthetic view transforms from storage tokens."""
from pathlib import Path
import os
assert os.environ['ARM63'] in ('C01','C11')
assert os.environ['PHASE63']=='smoke'
base=Path(__file__).with_name('cpt_b.py')
def prep():
    change('== "1,2,3"','== ("0,1,2" if os.uname().nodename=="mira-4090-5" else "1,2,3")')
    change('setup(net,cfg)','setup(net,cfg); register_task(net,opt,params)')
    change('record(batch,step,out,rank)','record(batch,step,out,rank); apply_physics(batch,step,rank)')
    change('opt.step()', '''trace["physics_grad"]=float(phys.weight.grad.norm())
            assert trace["physics_grad"]>0
            assert all(p.grad is None for p in net.model_ema.parameters())
            opt.step()''')
    change('torch.backends.cudnn.benchmark = False','torch.backends.cudnn.benchmark = False; torch.use_deterministic_algorithms(True)')
    change('config = {"arm": arm','config = {"arm": os.environ["ARM63"]')
    change('if smoke or completed % 500 == 0:', 'if smoke or completed % 500 == 0:')
    change('historical.reduce_gradients(params, WORLD)', '''reggrad=net.student.backbone.storage_tokens.grad
            assert reggrad is not None and torch.isfinite(reggrad).all()
            trace["storage_grad"]=float(reggrad.norm())
            historical.reduce_gradients(params, WORLD)''')

def apply_physics(batch,step,rank):
    global labels
    rng=torch.Generator().manual_seed(900000+step*3+rank)
    for k in ('collated_global_crops','collated_local_crops'):
        x=batch[k]
        y=torch.randint(2,(len(x),2),generator=rng)
        if k=='collated_global_crops': labels=y.float().cuda()
        def channel(v):return torch.tensor(v).view(1,3,1,1)
        mu=channel([.485,.456,.406])
        sd=channel([.229,.224,.225])
        raw=x.float()*sd+mu
        raw=torch.where(y[:,0,None,None,None].bool(),1-raw,raw)
        center=raw.mean((-2,-1),keepdim=True)
        raw=center+(raw-center)*(.8+.4*y[:,1,None,None,None])
        batch[k]=((raw.clamp(0,1)-mu)/sd).to(x)
    trace['transformed_sha']=hashlib.sha256(b''.join(batch[k].numpy().tobytes() for k in ('collated_global_crops','collated_local_crops'))).hexdigest()

def register_task(net,opt,params):
    global phys
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.random.default_generator.manual_seed(20261015)
        phys=torch.nn.Linear(1024,4,bias=False).cuda()
    params.extend(phys.parameters())
    opt.add_param_group(dict(params=list(phys.parameters()),lr_multiplier=1.,wd_multiplier=1.,is_last_layer=False))
    native=net.compute_losses
    def objective(**kw):
        loss,metrics=native(**kw)
        with torch.autocast('cuda',enabled=False):
            f=kw['student_global']['reg_pre_head'].flatten(0,1).float()
            assert f.shape==(32,4,1024)
            logits=phys(f.mean(1))[:,:2]
            patch=kw['student_global']['patch_pre_head'].flatten(0,1).float()
            assert patch.shape==(32,256,1024)
            patch_logit=phys(Reverse.apply(patch.mean(1)))[:,2:]
            leak=torch.nn.functional.binary_cross_entropy_with_logits(patch_logit,labels)
            trace['grl_bce']=leak.detach().item()
            trace['leak_acc']=float(((patch_logit.detach()>0)==labels.bool()).float().mean())
            aux=torch.nn.functional.binary_cross_entropy_with_logits(logits,labels)
            if kw['iteration'] in (0,199):
                grad=torch.autograd.grad(aux,f,retain_graph=True)[0]
                trace['aux_to_reg']=float(grad.norm())
                assert trace['aux_to_reg']>0
                g=torch.autograd.grad(leak,patch,retain_graph=True)[0]
                plain=torch.nn.functional.binary_cross_entropy_with_logits(phys(patch.mean(1))[:,2:],labels)
                alt=torch.autograd.grad(plain,patch)[0]
                assert torch.allclose(g,-alt) and g.norm()>0
                trace['grl_to_patch']=float(g.norm())
            trace['transform_acc']=float(((logits.detach()>0)==labels.bool()).float().mean())
            trace['aux_bce']=aux.detach().item()
            return loss.float()+0.1*aux+0.01*leak,metrics
    net.compute_losses=objective

body=base.read_text().replace("m.enabled63=os.environ['ARM63']=='C10'","m.enabled63=os.environ['ARM63']=='C11'")
exec(compile(body.replace('exec(compile(code','prep()\nexec(compile(code'),str(base),'exec'))
