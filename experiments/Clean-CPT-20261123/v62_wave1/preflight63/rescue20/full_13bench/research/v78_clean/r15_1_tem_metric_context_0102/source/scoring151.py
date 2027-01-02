from core import *
import numpy as np
exec(compile((R/'source/scoring.py').read_text().replace('from pre import *',''),str(R/'source/scoring.py'),'exec'))
def markers(x,r7):
 b,c,d=x
 q,n=nd.label((b>.85)&(c<.5)&(d>.25),np.ones((3,3)),output=np.int32)
 q[np.bincount(q.ravel())[q]<20]=0
 if r7:
  u,n=nd.label((q>0)|((b>.90)&(c<.20)&(d>.20)),np.ones((3,3)),output=np.int32)
  m=np.where(q>0,u,0);assert np.array_equal(m>0,q>0)
  return m
 return q

