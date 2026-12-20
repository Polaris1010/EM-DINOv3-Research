"""Run the verified GRL forward with FP32 diagnostics and full 30k serialization."""
from pathlib import Path
import os
variant=os.environ['ARM63']
assert variant in ('C01','C11') and os.environ['PHASE63']=='formal'
root3=Path(__file__).resolve().parent
smoke3=root3/'wave3_grl.py'
fp3=root3/'wave2_det.py'
exec('def mirror(net):'+fp3.read_text().split('def mirror(net):')[1].split('def compare(')[0])
def extend3():
    global code
    change('setup(net,cfg); register_task(net,opt,params)','setup(net,cfg); mirror(net); register_task(net,opt,params)')
    change('end = 200 if smoke else (30000 if arm == EARLY else 100000)','end = 30000')
    change('historical_D2_30k_then_100k','D2_warm5000_cosine25000')
    change('milestones = {15000, 30000, 45000, 60000, 80000, 100000}','milestones = {10000,20000,30000}')
    change('if not smoke and completed in milestones:', 'if completed in milestones:')
    change('if step == 30000 and arm == C0:', 'if step in milestones:')
    change('atomic(READY, receipt)','atomic(folder/"COMPLETE.json",receipt)')
    code=code.replace('if step == 30000:', 'if step in milestones:').replace('"model": arm','"model": variant')
    change('"optimizer": opt.state_dict()', '"physics_head":historical.full_state(phys),"optimizer": opt.state_dict()')
    change('assert smoke is False or start == 0','''identity.update(variant=variant,aux_weight=.1,leak_weight=.01,dependencies={p.name:historical.sha256(p) for p in [base,smoke3,fp3,root3/"grl.py"]})
    reference=(here/"w2_b/C01-aug/formal"/f"steps_rank{rank}.jsonl").open()
    assert all(identity[k]==read(here/"w2_b/C00/formal/config.json")[k] for k in ("manifest_sha256","config_sha256","p0_sha256","global_batch"))''')
    change('values.update(trace)', '''trace["parts_fp32"].update(aux=trace["aux_bce"],leak=trace["grl_bce"])
            trace["base_fp32"]=trace["loss_fp32"]
            trace["loss_fp32"]+=.1*trace["aux_bce"]+.01*trace["grl_bce"]
            values.update(trace)
            ref=json.loads(next(reference))
            assert all(ref[k]==values[k] for k in ("sample_chain","aug_sha","transformed_sha","views_sha","lr","step")),completed''')
proto=smoke3.read_text().replace("['PHASE63']=='smoke'","['PHASE63']=='formal'").replace(r'prep()\nexec(compile(code',r'prep()\nextend3()\nexec(compile(code')
assert 'extend3()' in proto
exec(compile(proto,str(smoke3),'exec'))
