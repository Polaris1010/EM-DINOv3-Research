import os,sys
from pathlib import Path
home=Path(__file__).parent
O1=Path(os.environ['o'])
sys.path.insert(0,str(O1))
os.environ.update(d=os.environ['f']+'/v76/ME2_official_dev_23_11',x=str(home),u=str(home))
src=(O1/'score.py').read_text()
start=src.index('dist=np.empty(B.shape')
end=src.index('for path in paths:',start)
src=src[:start]+"paths=['BCD']\n"+src[end:]
src=src.replace('from audit import *',"from audit import *\nO=home/'val'\nmodels=['R01_FG1_10k','R10_FG1_10k','R11_FG1_10k','N0_10k','C9_FG1_10k']")
assert 'terrain=dist if' in src and 'mask&=D>' in src
exec(compile(src,'internal_bcd','exec'))

