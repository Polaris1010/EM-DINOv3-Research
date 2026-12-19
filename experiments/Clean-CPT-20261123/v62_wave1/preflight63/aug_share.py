"""Cold restart test and 30k continuation of the paired preflight recipe."""
from pathlib import Path
import os
phase=os.environ['PHASE63']
variant=os.environ['ARM63']
assert phase in ('smoke','formal') and variant=='C01-aug'
base=Path(__file__).with_name('cpt_b.py')
def apply_physics(batch,step,rank):
    global labels
    rng=torch.Generator().manual_seed(900000+step*3+rank)
    for k in ('collated_global_crops','collated_local_crops'):
        x=batch[k]
        y=torch.randint(2,(len(x),2),generator=rng)
        if k=='collated_global_crops':
            trace['invert_count']=int(y[:,0].sum())
            trace['strong_contrast_count']=int(y[:,1].sum())
        def channel(v):return torch.tensor(v).view(1,3,1,1)
        mu=channel([.485,.456,.406])
        sd=channel([.229,.224,.225])
        raw=x.float()*sd+mu
        raw=torch.where(y[:,0,None,None,None].bool(),1-raw,raw)
        center=raw.mean((-2,-1),keepdim=True)
        raw=center+(raw-center)*(.8+.4*y[:,1,None,None,None])
        batch[k]=((raw.clamp(0,1)-mu)/sd).to(x)
    trace['transformed_sha']=hashlib.sha256(b''.join(batch[k].numpy().tobytes() for k in ('collated_global_crops','collated_local_crops'))).hexdigest()

def instrument():
    change('torch.cuda.set_device(rank)', '''torch.cuda.set_device(rank)
    total_b=torch.cuda.get_device_properties(rank).total_memory
    torch.cuda.set_per_process_memory_fraction(12*2**30/total_b,rank)
    assert torch.cuda.mem_get_info()[0]>13*2**30''')
    change('values.update(trace)', '''values.update(trace)
            values["own_reserved"]=torch.cuda.max_memory_reserved()
            values["free_bytes"]=free''')
    change('record(batch,step,out,rank)','record(batch,step,out,rank); apply_physics(batch,step,rank)')
    change('torch.backends.cudnn.benchmark = False','torch.backends.cudnn.benchmark = False; torch.use_deterministic_algorithms(True)')
    change('== "1,2,3"', '== os.environ["CLEAN_GPU_UUIDS"]')
    change('historical_D2_30k_then_100k','D2_warm5000_cosine25000')
    change('start = 30000 if arm == LATE else 0','start = int(phase=="restart")')
    change('end = 200 if smoke else (30000 if arm == EARLY else 100000)','end = 30000 if phase=="formal" else 200')
    change('assert smoke is False or start == 0','identity.update(variant=variant, recipe=historical.sha256(base))')
    change('config = {"arm": arm','config = {"arm": variant')
    change('if arm == LATE:\n        receipt, folder = parent(identity)', '''if start:
        folder = out.parent / "fresh/checkpoints/step000000001"
        receipt = read(folder/"metadata.json")
        if rank==0: assert historical.sha256(folder/"full.pth")==receipt["full_sha256"]
        dist.barrier()''')
    change('saved["model"] == C0','saved["model"] == variant')
    change('milestones = {15000, 30000, 45000, 60000, 80000, 100000}', 'milestones = {1} if phase=="fresh" else {10000,20000,30000}')
    change('if not smoke and completed in milestones:', 'if completed in milestones:')
    change('if step == 30000 and arm == C0:', 'if step in milestones:')
    change('atomic(READY, receipt)','atomic(folder/"COMPLETE.json",receipt)')
    global code
    code=code.replace('if step == 30000:', 'if step in milestones:').replace('"model": arm','"model": variant')
    change('setup(net,cfg)','setup(net,cfg); mirror(net)')
    change('atomic(out / f"result_rank{rank}.json", values)', '''if phase=="restart":
        compare(out,rank,net,values)
    atomic(out / f"result_rank{rank}.json", values)''')

def mirror(net):
    native=net.compute_losses
    def logged(**kw):
        loss,metrics=native(**kw)
        with torch.no_grad(),torch.autocast('cuda',enabled=False):
            args=kw.copy()
            for k in ('student_global','student_local','teacher_global'):
                args[k]={key:(x.detach().float() if torch.is_tensor(x) and x.is_floating_point() else x) for key,x in kw[k].items()}
            args['masks_weight']=kw['masks_weight'].float()
            total,parts=native(**args)
            assert total.dtype==torch.float32 and torch.isfinite(total)
            trace['loss_fp32']=total.item()
            trace['parts_fp32']={k:float(x) for k,x in parts.items() if 'loss' in k}
            assert all(x.dtype==torch.float32 for x in parts.values() if torch.is_tensor(x))
        return loss,metrics
    net.compute_losses=logged

def compare(out,rank,net,v):
    v['pid']=os.getpid()
    ref=out.parent/'fresh'
    if phase=='restart':
        old=read(ref/f'result_rank{rank}.json')
        assert old['pid']!=v['pid']
        for k in ('sample_chain','views_sha','aug_sha','step','lr'):
            assert old[k]==v[k],k
        for k in ('loss_fp32','grad_norm'):
            assert math.isclose(old[k],v[k],abs_tol=1e-6,rel_tol=1e-5),(k,old[k],v[k])
        for k,x in old['parts_fp32'].items():
            assert abs(x-v['parts_fp32'][k])<1e-5,k
    if rank==0:
        for k,module in [('student',net.student),('teacher',net.model_ema)]:
            file=ref/(k+'.pth')
            if phase=='fresh':
                torch.save(module.state_dict(),file)
            else:
                prev=torch.load(file,map_location='cpu',weights_only=True,mmap=True)
                current=module.state_dict()
                assert current.keys()==prev.keys()
                delta=max((v0.detach().cpu().float()-prev[n].float()).abs().max().item() for n,v0 in current.items() if v0.numel())
                v[k+'_max_abs']=delta
                print(k,delta,flush=True)
                assert delta<=1e-6
    dist.barrier()
body=base.read_text()
assert body.count('exec(compile(code')==1
exec(compile(body.replace('exec(compile(code','instrument()\nexec(compile(code'),str(base),'exec'))
