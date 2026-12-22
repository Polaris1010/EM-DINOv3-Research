"""Cold restart test and 30k continuation of the paired preflight recipe."""
from pathlib import Path
import os
phase=os.environ['PHASE63']
variant=os.environ['ARM63']
assert phase in ('smoke','formal') and variant=='C00-sqrtN'
base=Path(__file__).with_name('cpt_b.py')
def instrument():
    change('torch.backends.cudnn.benchmark = False','torch.backends.cudnn.benchmark = False; torch.use_deterministic_algorithms(True)')
    change('== "1,2,3"', '== ("0,1,2" if os.uname().nodename=="mira-4090-5" else "1,2,3")')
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
    change('atomic(out / f"result_rank{rank}.json", values)', '''if phase!="formal":
        assert values["step"]==200
    atomic(out / f"result_rank{rank}.json", values)''')

    change('dataset = Views','install_sampling()\n    dataset = Views')
def install_sampling():
    import ssl_full_data as loader
    old=loader.choose
    pool=read(MANIFEST)['mitoverse']
    groups=pool['sampling_groups']
    lengths={x['volume_id']:x['legal_slices'] for x in pool['volumes']}
    counts={k:sum(lengths[v] for a in g.values() for v in a) for k,g in groups.items()}
    assert len(counts)==12 and counts['haberl18']==20 and counts['xiao18']==24,counts
    src=inspect.getsource(old)
    assert src.count('rng.choice(sources)')==1
    env=dict(old.__globals__,weights={k:n**.5 for k,n in counts.items()})
    exec(src.replace('rng.choice(sources)','rng.choices(sources,weights=[weights[k] for k in sources],k=1)[0]'),env)
    loader.choose=env['choose']
    print('sqrtN legal slices',counts,flush=True)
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

body=base.read_text().replace("trace.clear()", """trace.clear()
    trace['sources']=dict(Counter(x['source'] for x in loc if x['domain']=='MitoVerse'))""")
assert body.count('exec(compile(code')==1
exec(compile(body.replace('exec(compile(code','instrument()\nexec(compile(code'),str(base),'exec'))


if __name__=='__mp_main__':
    install_sampling()
    import ssl_full_data as patched
    assert Views.raw.__globals__['choose'] is patched.choose
