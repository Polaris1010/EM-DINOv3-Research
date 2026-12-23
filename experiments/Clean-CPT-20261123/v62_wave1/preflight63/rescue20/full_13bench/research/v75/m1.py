from pathlib import Path
import sys,os
A=Path(__file__).parent
sys.path.insert(0,os.getcwd())
from gate import Select
old=Path('rescue20/bcd10k').resolve()
s=(old/'train.py').read_text()
mode=sys.argv[2].split('_')[0]
assert mode in ('G3','S7','G5')
s=s[:s.index('assert {')]+s[s.index('assert (pre/'):]
s=s.replace("R=Path(__file__).resolve().parent","R=old").replace("out=R/run","out=A/run")
s=s.replace('RealGeometry(self.network,vit)','Select(self.network,vit,mode)')
s=s.replace('        return components.sum()',"""        aux=0.
        if mode=='G5' and outs[0].shape[-1]>2 and trainer.network.training:
            ok,y=unpack(targets[0])
            aux=.1*trainer.network.benefit(y,ok)
        self.aux=float(aux)
        return components.sum()+aux""")
s=s.replace('        res=super().train_step(batch)',"""        ref=json.loads(next(baselog))
        assert ref['data_sha']==h and sample['target']==ref['target'] and sample['source']==ref['source'] and lr==ref['lr']
        if mode=='G5':self.network.ema_target(batch['data'].cuda())
        res=super().train_step(batch)
        q=self.network.q
        q=q if mode=='S7' else q.weight
        sample.update(gate_mean=self.network.gs[0].detach().sigmoid().mean((0,2,3,4)).tolist(),gate_grad_norm=float(q.grad.norm()),aux=self.loss.aux)
        if self.n in (200,2000):
            assert any(t['gate_grad_norm']>0 for t in log)
            assert trainer.versions==[p._version for p in vit.parameters()]
            print('paired gate PASS',self.n,flush=True)""")
s=s.replace('in (2000,6000','in (200,2000,6000')
baselog=(old/'FG1_BCD_10k/trace.jsonl').open()
exec(compile(s,'m1_paired','exec'))
