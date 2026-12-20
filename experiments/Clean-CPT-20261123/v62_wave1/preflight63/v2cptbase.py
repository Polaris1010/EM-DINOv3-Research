"""Instrument the SHA-pinned local Clean-CPT recipe without editing its sources."""
from pathlib import Path
import os,sys,hashlib,inspect,textwrap,types
here=Path(__file__).resolve().parent
source=here.parents[3]/'clean_cpt_20261123/code/train_clean.py'
assert hashlib.sha256(source.read_bytes()).hexdigest()=='a6754f11240262cb558f9eaabda58519eee8b69a6071a47ab468d7bfa9bd41c9'
code=source.read_text().split('if __name__')[0]
def change(a,b):
    global code
    assert code.count(a)==1,a
    code=code.replace(a,b)
change('ROOT = Path(__file__).resolve().parents[1]','ROOT = source.parents[1]')
change('out = ROOT / ("smoke" if smoke else "runs") / arm','out = here / os.environ["RUN63"]')
change('dataset = CleanImages','setup(net,cfg)\n    dataset = Views')
change('collate_fn=Collate(cfg)','collate_fn=Recorded(cfg)')
change('batch.pop("_sample_locations")','record(batch,step,out,rank)')
change('historical.reduce_gradients(params, WORLD)','assert all(p.grad is None for p in net.model_ema.parameters())\n            historical.reduce_gradients(params, WORLD)')
change('opt.step()','opt.step()')
change('if smoke or completed % 500 == 0:', '''values.update(trace)
            values["grad_shared"]=float(next(p for p in params if p.grad is not None).grad.norm())
            if smoke or completed % 500 == 0:''')
exec(compile(code,str(source),'exec'))
import torchvision.transforms.v2 as v2
from collections import Counter
trace={}
scales={}
class Views(CleanImages):
    def __getitem__(self,i):
        rrc=v2.RandomResizedCrop
        orig=rrc.make_params
        views=[]
        def capture(m,*args,**kwargs):
            p=orig(m,*args,**kwargs)
            views.append([int(p[k]) for k in ('top','left','height','width')])
            return p
        rrc.make_params=capture
        try:sample,loc=super().__getitem__(i)
        finally:rrc.make_params=orig
        assert len(views)==2+len(sample['local_crops']),views
        spacing=None
        if loc['domain']!='CEM1.5M':
            row=self.row_index[loc['volume_id']]
            assert row['voxel_size_unit']=='nm'
            spacing=row['voxel_size'][1::-1]
        return sample,loc,(views,spacing)
class Recorded(Collate):
    def __call__(self,samples):
        batch=super().__call__([(s,l) for s,l,v in samples])
        batch['views']=[v for s,l,v in samples]
        return batch
def record(batch,step,out,rank):
    loc=batch.pop('_sample_locations')
    vs=batch.pop('views')
    trace.clear()
    trace['mv']=sum(x[1] is not None for x in vs)
    trace['views_sha']=hashlib.sha256(json.dumps(vs).encode()).hexdigest()
    trace['aug_sha']=hashlib.sha256(b''.join(batch[k].numpy().tobytes() for k in ('collated_global_crops','collated_local_crops','collated_masks'))).hexdigest()
    for hw,indices in [(16,range(2)),(7,range(2,len(vs[0][0])))]:
        # reference pixel size 12 nm, native CEM spacing unknown => unchanged RoPE
        scale=[[a*b/(16*hw*12.) for a,b in zip(v[j][2:],s)] if s else [1.,1.] for j in indices for v,s in vs]
        scales[hw]=torch.tensor(scale,device='cuda')
        trace[str(hw)+'_scale_mean']=float(scales[hw].mean())
    if step==0:atomic(out/f'views_rank{rank}.json',vs)
def setup(net,cfg,opt,params):
    global gate,gate_ema
    gate=torch.nn.Parameter(torch.zeros((),device='cuda'))
    gate_ema=gate.detach().clone()
    params.append(gate)
    opt.add_param_group(dict(params=[gate],lr_multiplier=1.,wd_multiplier=0.,is_last_layer=False))
    assert not cfg.crops.get('local_crops_subset_of_global_crops',False)
    for role,model in [('student',net.student),('teacher',net.model_ema)]:
        m=model.backbone.rope_embed
        src=textwrap.dedent(inspect.getsource(type(m).forward))
        assert src.count('angles = 2 * math.pi')==1
        src=src.replace('return (sin, cos)','''if self.enabled63:
        assert H==W and H in scales
        a=angles.reshape(1,H*W,2,2,-1).float()
        u=scales[H].clamp(.5,2.).log()
        w=(self.periods.float()>self.periods.float().median()).float()
        d=(a*torch.expm1(self.gate_v2.tanh()*u[:,None,None,:,None]*w)).reshape(len(u),1,H*W,-1)
        s,c=sin.float(),cos.float()
        return (s*d.cos()+c*d.sin()).to(sin),(c*d.cos()-s*d.sin()).to(cos)
    return (sin, cos)''')
        scope=dict(type(m).forward.__globals__,scales=scales)
        exec(src,scope)
        original=m.forward
        m.enabled63=False
        fn=types.MethodType(scope['forward'],m)
        for hw in (7,16):
            state=torch.cuda.get_rng_state()
            ref=original(H=hw,W=hw)
            torch.cuda.set_rng_state(state)
            assert all(torch.equal(a,b) for a,b in zip(ref,fn(H=hw,W=hw)))
            torch.cuda.set_rng_state(state)
        object.__setattr__(m,'gate_v2',gate if role=='student' else gate_ema)
        m.enabled63=True
        for hw in (7,16):
            scales[hw]=torch.tensor([[.5,2.],[1.,1.]],device='cuda')
            state=torch.cuda.get_rng_state()
            ref=original(H=hw,W=hw)
            torch.cuda.set_rng_state(state)
            test=fn(H=hw,W=hw)
            assert all(torch.equal(a.expand_as(b),b) for a,b in zip(ref,test))
            torch.cuda.set_rng_state(state)
        print(role,'rope_max_abs_diff=0')
        m.forward=fn
        print(role,'off_equivalence_pass',m.enabled63,flush=True)
    def tap(m,args,output):
        if not trace or 'erank' in trace:return
        with torch.no_grad(), torch.autocast("cuda",enabled=False):
            o=output[0] if isinstance(output,list) else output
            t=o['x_norm_patchtokens'][0].detach().float()
            e=torch.linalg.eigvalsh((t-t.mean(0))@(t-t.mean(0)).T).clamp_min(0).sqrt()
            p=e/e.sum()
            trace['erank']=float((-(p*p.clamp_min(1e-12).log()).sum()).exp())
    net.model_ema.backbone.register_forward_hook(tap)
if __name__=='__main__':run(C0,'smoke')
