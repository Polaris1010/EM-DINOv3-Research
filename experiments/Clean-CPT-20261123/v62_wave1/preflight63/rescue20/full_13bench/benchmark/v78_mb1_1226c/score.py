from mbdata import *
import math
from collections import Counter
O=Path(os.environ['mb'])
models=models78
V=set(M)
src=(Path(os.environ['o'])/'score.py').read_text().replace('from audit import *','').replace('from revised_sources import check','')
src=src[:src.index('_,g,*m=check(key)')]+"""gt=load78(key,False)
assert gt.shape==B.shape
ok=np.ones(gt.shape,bool)
valid=gt.size
sp=np.array(sp78[key]);K=math.ceil(15e6/sp.prod())
"""+src[src.index('rim=np.zeros_like'):]
src=src[:src.index('center=np.zeros_like')]+"""cc=cc3d.connected_components(support,connectivity=6)
sizes=np.bincount(cc.ravel())
info['components']=len(sizes)-1
(root/'pipeline.json').write_text(json.dumps(info))
paths=['BCD']
"""+src[src.index('for path in paths:'):]
exec(compile(src,'mb1_locked','exec'))
