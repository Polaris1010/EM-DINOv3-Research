import os,sys,hashlib,json,time,math,resource
from pathlib import Path
import numpy as np
Y=Path(os.environ['y'])
sys.path[:0]=[os.environ['mb'],os.environ['t']]
import mbdata as mb78,testset as ts
models=['N0_10k','R11_FG1_10k','C9_FG1_10k','P0_FG1_10k','APG']
keys=list(mb78.M)+[k for k in ts.case if k!=ts.pyra]
assert len(keys)==16
def image(k):return mb78.load78(k,True) if k in mb78.M else ts.load24(k,'image')
def path(j,k):return (Path(os.environ['mb']) if k in mb78.M and j!='APG' else Y)/'val'/(j+'_'+k)
def save(p,x):
 t=p.with_suffix('.tmp')
 with t.open('x') as a:json.dump(x,a)
 t.rename(p)
if __name__=='__main__':
 j,k=sys.argv[1:]
 assert j=='APG' and k in keys
 w=path(j,k);w.mkdir()
 x=image(k)
 print(k,x.shape,x.dtype)
 np.save(w/'input.npy',x)
