import os,sys,subprocess
from pathlib import Path
A=Path(__file__).parent
old=Path('rescue20/bcd10k').resolve()
sys.path.insert(0,str(old))
orig=(old/'predict.py').read_text().split('start=time.time()\nprobs=')[0]
name=sys.argv[1]
assert name in ('N2_FG0_BCD_10k','FG1_BCD_10k')
for factor in (0.,.25,.5,.75,1.,1.25):
 for i,key in enumerate(('jiang25_vol2','muller21_high_c1')):
  dest=A/f'alpha_{name}_{factor}'/key
  if (A/(dest.parent.name+'_'+key+'.json')).exists():continue
  if not (dest/'READY').exists():
   s=orig.replace('    model.eval()',"""    model.eval()
    def scale(m,args,out):
        return [x+factor*(y-x) for x,y in zip(args[1],out)]
    model.fusion.register_forward_hook(scale)""")
   s=s[:s.index('dest=R/')]+s[s.index('def prepare():'):]
   dest.mkdir(parents=True,exist_ok=True)
   scope=dict(factor=factor,__file__=__file__)
   sys.argv=[__file__,name,key]
   exec(s,scope)
   probs=scope['main'](key,dest)
   for c,p in zip('bcd',probs):scope['np'].save(dest/(c+'.npy'),p)
   (dest/'READY').touch()
   del probs,scope,p
  subprocess.run([sys.executable,'-B',str(A/'swap.py'),str(i),str(dest)],check=True)
