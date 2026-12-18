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
change('end = 200 if smoke', 'end = 2 if smoke')
change('for step in range(start, end):','''for trial,step in enumerate((0,1,1)):
            if trial==2:
                import io
                buffer.seek(0)
                q=torch.load(buffer,map_location="cpu",weights_only=False)
                for key,module in modules.items():module.load_state_dict(q[key],strict=True)
                opt.load_state_dict(q["optimizer"])
                chain=q["chain"]
                dataset=Views(cfg,1,2,rank)
                iterator=iter(DataLoader(dataset,batch_size=BATCH,num_workers=0,collate_fn=Recorded(cfg),generator=torch.Generator().manual_seed(seed+rank)))
                previous_rng=q["rng"]
                del q
''')
change('index = batch.pop("_first_index")','''if trial==2:historical.restore_rng(previous_rng)
            index = batch.pop("_first_index")''')
change('assert torch.isfinite(loss)','''assert torch.isfinite(loss)
            trace["loss_dtype"]=str(loss.dtype)''')
change('completed = step + 1','''completed = step + 1
            if trial==0:
                import io
                modules=dict(student=net.student,ema=net.model_ema,dino=net.dino_loss,ibot=net.ibot_patch_loss)
                buffer=io.BytesIO()
                torch.save({**{k:m.state_dict() for k,m in modules.items()},"optimizer":opt.state_dict(),"chain":chain,"rng":historical.rng_state()},buffer)
            if trial==1:
                ref=(chain,trace["aug_sha"],trace["views_sha"],float(loss.detach()),float(norm))
                refw=[p.detach().cpu().clone() for module in (net.student,net.model_ema) for p in module.parameters()]
            if trial==2:
                test=(chain,trace["aug_sha"],trace["views_sha"],float(loss.detach()),float(norm))
                delta=max(float((p.detach().cpu()-w).abs().max()) for p,w in zip((p for module in (net.student,net.model_ema) for p in module.parameters()),refw))
                print("RESTORE",rank,ref,test,delta,flush=True)
                assert ref[:3]==test[:3] and delta<1e-6
''')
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
        # reference pixel size 8 nm, native CEM spacing unknown => unchanged RoPE
        scale=[[a*b/(16*hw*8.) for a,b in zip(v[j][2:],s)] if s else [1.,1.] for j in indices for v,s in vs]
        scales[hw]=torch.tensor(scale,device='cuda')
        trace[str(hw)+'_scale_mean']=float(scales[hw].mean())
    if step==0:atomic(out/f'views_rank{rank}.json',vs)
def setup(net,cfg):
    assert not cfg.crops.get('local_crops_subset_of_global_crops',False)
    for role,model in [('student',net.student),('teacher',net.model_ema)]:
        m=model.backbone.rope_embed
        src=textwrap.dedent(inspect.getsource(type(m).forward))
        assert src.count('angles = 2 * math.pi')==1
        src=src.replace('return (sin, cos)','''if self.enabled63:
        assert H==W and H in scales
        a=angles.reshape(H*W,2,2,-1)[None]*scales[H][:,None,None,:,None].to(angles)
        a=a.reshape(len(a),1,H*W,-1)
        return a.sin(),a.cos()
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
        m.enabled63=os.environ['ARM63']=='C10'
        m.forward=fn
        print(role,'off_equivalence_pass',m.enabled63,flush=True)
    original_loss=net.compute_losses
    def debug_loss(**kw):
        loss,metrics=original_loss(**kw)
        if kw['iteration']==0:
            blobs=[kw['student_global']['cls_after_head'],kw['student_local']['cls_after_head'],kw['student_global']['masked_patch_after_head']]
            for key,feature in zip(['dino_global_crops_loss','dino_local_crops_loss','ibot_loss','koleo_loss'],blobs+[kw['student_global']['cls_pre_head']]):
                grad=torch.autograd.grad(metrics[key],feature,retain_graph=True)[0]
                trace[key+'_activation_grad']=float(grad.float().norm())
                assert torch.isfinite(grad).all()
        return loss,metrics
    net.compute_losses=debug_loss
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
