"""Same BCD trainer, permit the Clean-C0 zero-gate arm and verify paired batches."""
from pathlib import Path
import sys
root=Path(__file__).resolve().parent
assert sys.argv[1:]==['N2','N2_FG0_BCD_ME2CEM_10k']
s=(root/'train.py').read_text()
assert s.count("if 'FG1' in run:")==1 and s.count('}[run]==arm')==1
s=s.replace('}[run]==arm',",'N2_FG0_BCD_ME2CEM_10k':'N2'}[run]==arm")
s=s.replace("        res=super().train_step(batch)","""        if self.n==0:
            assert not torch.count_nonzero(self.network.fusion.gates)
            print('Confirmed FG0 zero init',flush=True)
        res=super().train_step(batch)""")
exec(compile(s,str(root/'train.py'),'exec'))
