from pathlib import Path
import sys,os
sys.path.insert(0,os.getcwd())
from controls import Select
A=Path(__file__).parent
mode,index,step=sys.argv[1:]
assert mode in ['C7','C8','C9'] and step in ['200','2000','10000']
key=['jiang25_vol2','muller21_high_c1'][int(index)]
dest=A/(mode+'_'+step)/key
dest.mkdir(parents=True,exist_ok=True)
if (dest/'READY').exists():sys.exit()
s=Path('rescue20/bcd10k/predict.py').read_text().split('sys.path.insert(0,str(front))')[0]
s=s[:s.index('name,key=sys.argv')]+"""internal=True
trial=mode+'_FG1_10k'
step=int(step)
"""+s[s.index('def prepare():'):]
s=s.replace('arm=str(R/trial)','arm=str(A/trial)').replace('model=RealGeometry(cnn,load_enc','model=Select(cnn,load_enc').replace('[arm],out))','[arm],out),mode).cuda()')
assert 'Select(cnn,' in s and 'mode).cuda()' in s
exec(s)
